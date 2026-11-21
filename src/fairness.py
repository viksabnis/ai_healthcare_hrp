"""
Fairness & population-correction layer.

Three distinct tools, for three distinct problems:

1. `compute_population_weights`  — REPRESENTATION GAP.
   Importance weights w(x) = p_target(x) / p_data(x) obtained by raking (iterative proportional
   fitting) the cohort to target demographic marginals (e.g. US Census age-band x sex x race).
   Use them for weighted training and for weighted conformal calibration (Tibshirani et al. 2019),
   so guarantees hold for the *deployment* population rather than the training one.

2. `MondrianConformalDDx`          — PERFORMANCE GAP.
   One non-conformity quantile per group -> P(Y in C | group) >= 1 - alpha for every group,
   not merely on average. Small groups get wider (honest) sets; groups below `min_group_n`
   fall back to the (optionally weighted) global threshold.

3. `MultiGroupACI`                 — DRIFT, FIXED AS IT OCCURS.
   Adaptive Conformal Inference with one alpha_t per group. If coverage on a group starts to
   slip mid-stream, only that group's threshold widens.

Plus `subgroup_audit`, which turns any policy's outputs into a per-group table of
coverage, set size, confident-error rate, and testing cost — the table that makes bias visible.

None of these repair *label* bias (ICD codes that already encode biased care). Say so in the report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- group helpers
AGE_BINS = [0, 40, 55, 65, 75, 120]
AGE_LABELS = ["18-39", "40-54", "55-64", "65-74", "75+"]

RACE_MAP = [  # ordered: first match wins. Handles MIMIC-IV `admissions.race` AND eICU `patient.ethnicity`.
    ("CAUCASIAN", "White"), ("WHITE", "White"),
    ("AFRICAN", "Black"), ("BLACK", "Black"),
    ("HISPANIC", "Hispanic"), ("LATINO", "Hispanic"),
    ("ASIAN", "Asian"),
    # Missing race is its own stratum (post-review): it must not be raked as if it were a minority group.
    ("UNKNOWN", "Unknown"), ("UNABLE", "Unknown"), ("DECLINED", "Unknown"),
]


def coarse_race(s: pd.Series) -> pd.Series:
    out = pd.Series("Other", index=s.index, dtype=object)
    up = s.fillna("UNKNOWN").astype(str).str.upper()
    assigned = pd.Series(False, index=s.index)
    for key, label in RACE_MAP:
        hit = up.str.contains(key, regex=False) & ~assigned
        out[hit] = label
        assigned |= hit
    return out


def race3(race_grp: pd.Series) -> pd.Series:
    """Coarse 3-level grouping for small cohorts (eICU fully-observed): White / Black / Other+Unknown."""
    return race_grp.where(race_grp.isin(["White", "Black"]), "Other/Unknown")


def add_group_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age_band"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False).astype(str)
    df["sex"] = np.where(df["gender_num"] == 1, "M", np.where(df["gender_num"] == 0, "F", "U"))
    df["race_grp"] = coarse_race(df["race"]) if "race" in df.columns else "Unknown"
    df["race3"] = race3(df["race_grp"])
    df["group"] = df["sex"] + "|" + df["age_band"] + "|" + df["race_grp"]
    return df


# --------------------------------------------------------------------------- 1. population weights
# Fallback only. The pipeline rakes to the DEPLOYMENT site's own marginals (target_marginals_from(eICU)).
DEFAULT_TARGET_MARGINALS = {
    "sex": {"M": 0.49, "F": 0.51},
    "age_band": {"18-39": 0.38, "40-54": 0.24, "55-64": 0.16, "65-74": 0.13, "75+": 0.09},
    "race_grp": {"White": 0.59, "Black": 0.13, "Hispanic": 0.19, "Asian": 0.06, "Other": 0.03},
}


def target_marginals_from(target_df: pd.DataFrame, source_df: pd.DataFrame,
                          cols=("sex", "age_band", "race_grp")) -> dict:
    """
    Marginals of a real deployment population (e.g. eICU). 'Unknown' race keeps the SOURCE share
    (neutral weight), and known race categories are rescaled to fill the remainder.
    """
    out = {}
    for c in cols:
        t = target_df[c].value_counts(normalize=True)
        if c == "race_grp":
            src_unk = float((source_df[c] == "Unknown").mean())
            known = t.drop("Unknown", errors="ignore")
            known = known / known.sum() * (1 - src_unk)
            t = pd.concat([known, pd.Series({"Unknown": src_unk})])
        out[c] = t.to_dict()
    return out


def compute_population_weights(df: pd.DataFrame, target: dict | None = None,
                               n_iter: int = 50, clip: tuple[float, float] = (0.2, 5.0)) -> np.ndarray:
    """Raking / iterative proportional fitting to target marginals. Returns weights with mean 1, max <= clip[1]."""
    target = target or DEFAULT_TARGET_MARGINALS
    w = np.ones(len(df))
    for _ in range(n_iter):
        for col, marg in target.items():
            if col not in df.columns:
                continue
            cur = pd.Series(w).groupby(df[col].values).sum()
            cur = cur / cur.sum()
            for level, p_t in marg.items():
                if level in cur.index and cur[level] > 0:
                    w[df[col].values == level] *= p_t / cur[level]
    for _ in range(20):  # clip and renormalise until the stated bound actually holds
        w = np.clip(w / w.mean(), *clip)
        if w.max() <= clip[1] + 1e-9 and abs(w.mean() - 1) < 1e-6:
            break
    return w / w.mean()


# --------------------------------------------------------------------------- shared quantile
def conformal_quantile(scores: np.ndarray, alpha: float, weights: np.ndarray | None = None) -> float:
    """Split-conformal quantile; weighted version follows Tibshirani et al. (2019)."""
    order = np.argsort(scores)
    s = scores[order]
    if weights is None:
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        return float(s[min(k, n) - 1])
    w = weights[order]
    # test point gets weight equal to the mean calibration weight (unknown x -> neutral)
    w_total = w.sum() + w.mean()
    cum = np.cumsum(w) / w_total
    idx = np.searchsorted(cum, 1 - alpha, side="left")
    return float(s[min(idx, len(s) - 1)])


# --------------------------------------------------------------------------- 2. Mondrian conformal
class MondrianConformalDDx:
    def __init__(self, alpha: float = 0.10, min_group_n: int = 50):
        self.alpha, self.min_n = alpha, min_group_n
        self.tau: dict[str, float] = {}
        self.group_n: dict[str, int] = {}

    def calibrate(self, probs: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  weights: np.ndarray | None = None):
        scores = 1.0 - probs[np.arange(len(y)), y]
        self.tau["__global__"] = conformal_quantile(scores, self.alpha, weights)
        for g in np.unique(groups):
            m = groups == g
            self.group_n[g] = int(m.sum())
            if m.sum() >= self.min_n:
                self.tau[g] = conformal_quantile(scores[m], self.alpha, None if weights is None else weights[m])
            else:
                self.tau[g] = self.tau["__global__"]
        return self

    def predict_set(self, p: np.ndarray, group: str) -> list[int]:
        tau = self.tau.get(group, self.tau["__global__"])
        s = np.where(1.0 - p <= tau)[0].tolist()
        return s or [int(np.argmax(p))]


# --------------------------------------------------------------------------- 3. multi-group ACI
class MultiGroupACI:
    """One online-adapted alpha per group; falls back to a shared alpha for unseen groups."""

    def __init__(self, base_scores: np.ndarray, alpha: float = 0.10, gamma: float = 0.02):
        self.cal_scores = np.sort(base_scores)
        self.alpha, self.gamma = alpha, gamma
        self.alpha_g: dict[str, float] = {}

    def _set(self, p, a):
        tau = conformal_quantile(self.cal_scores, a)
        s = np.where(1.0 - p <= tau)[0].tolist()
        return s or [int(np.argmax(p))]

    def run(self, probs: np.ndarray, y: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
        rows = []
        for i in range(len(y)):
            g = groups[i]
            a = self.alpha_g.get(g, self.alpha)
            s = self._set(probs[i], a)
            err = 0.0 if int(y[i]) in s else 1.0
            self.alpha_g[g] = float(np.clip(a + self.gamma * (self.alpha - err), 0.01, 0.5))
            rows.append({"group": g, "covered": 1 - err, "set_size": len(s), "alpha_t": a})
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------- audit
def subgroup_audit(groups: np.ndarray, y: np.ndarray, sets: list[list[int]],
                   costs: np.ndarray, by: np.ndarray | None = None) -> pd.DataFrame:
    """Per-group coverage, set size, confident-error rate, mean cost. `by` overrides the grouping key."""
    key = groups if by is None else by
    df = pd.DataFrame({
        "group": key,
        "covered": [int(y[i]) in sets[i] for i in range(len(y))],
        "set_size": [len(s) for s in sets],
        "confident_error": [len(sets[i]) == 1 and int(y[i]) not in sets[i] for i in range(len(y))],
        "cost": costs,
    })
    out = df.groupby("group").agg(n=("covered", "size"), coverage=("covered", "mean"),
                                  mean_set_size=("set_size", "mean"),
                                  confident_error_rate=("confident_error", "mean"),
                                  mean_cost=("cost", "mean"))
    return out.sort_values("n", ascending=False)


# --------------------------------------------------------------------------- equity-constrained stewardship
class EquityStopRule:
    """
    Risk control on the POLICY's stopping decision, not just on the prediction.

    For each group g, choose the largest set size k_g such that, on calibration data, stopping whenever
    |C(s)| <= k_g keeps the group's confident-miss rate <= epsilon (a confident miss = |C|=1 and Y not in C,
    or more generally Y not in C when we chose to stop). The wrapped policy may STOP only when |C| <= k_g
    (or when no bundles remain). Groups with too little calibration data inherit the strictest k.

    Effect: the bandit cannot 'save money' by stopping early on a group where the model is unreliable.
    Report per-group cost alongside per-group miss rate: the equity price is explicit, not hidden.
    """

    def __init__(self, epsilon: float = 0.10, min_group_n: int = 30, max_set: int = 9):
        self.eps, self.min_n, self.max_set = epsilon, min_group_n, max_set
        self.k_g: dict[str, int] = {}

    def calibrate(self, probs_by_stage: list[np.ndarray], y: np.ndarray, groups: np.ndarray, conformal) -> "EquityStopRule":
        """
        probs_by_stage: list of (n, K) posteriors for the same patients at several workup stages
        (e.g. vitals-only, +B1, +B1B2, ...). Pools (set, miss) pairs across stages so the rule sees
        what stopping at a given set size would have cost.

        k_g = the LARGEST k such that P(Y not in C | |C| <= k, group g) <= epsilon.
        k_g = 0 means 'no early stop is safe for this group' (order everything). Note: with a conformal
        set at miss rate ~alpha, epsilon < alpha is infeasible by construction — sweep epsilon >= alpha.
        """
        recs = []
        for P in probs_by_stage:
            for i in range(len(y)):
                s = conformal.predict_set(P[i])
                recs.append((groups[i], len(s), int(y[i]) not in s))
        d = pd.DataFrame(recs, columns=["g", "size", "miss"])
        strictest = self.max_set
        for g, dg in d.groupby("g"):
            if len(dg) // max(1, len(probs_by_stage)) < self.min_n:
                continue
            k_ok = 0
            for k in range(1, self.max_set + 1):
                sub = dg[dg["size"] <= k]
                if len(sub) >= 10 and sub["miss"].mean() <= self.eps:
                    k_ok = k
            self.k_g[g] = k_ok
            strictest = min(strictest, k_ok)
        self.k_g["__default__"] = strictest
        return self

    def wrap(self, base_policy, conformal, group_of_row):
        """Returns a policy fn(i, p, act) that overrides STOP when the group's set is still too wide."""
        def policy(i, p, act):
            a = base_policy(i, p, act)
            if a != 0:
                return a
            k = self.k_g.get(group_of_row[i], self.k_g.get("__default__", 0))
            if len(conformal.predict_set(p)) <= k:
                return 0
            avail = [b for b in [1, 2, 3, 4] if b not in act]
            return min(avail, key=lambda b: BUNDLE_COSTS_REF[b]) if avail else 0
        return policy


# imported lazily to avoid a circular import at module load
try:
    from .bandit_stewardship import BUNDLE_COSTS as BUNDLE_COSTS_REF
except Exception:  # pragma: no cover
    BUNDLE_COSTS_REF = {1: 15.0, 2: 35.0, 3: 65.0, 4: 90.0}
