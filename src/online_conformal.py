"""
Extension C' (exploratory, NOT pre-registered): better online conformal updates for temporal drift.

Pre-registered experiment A found that only online ACI (Gibbs & Candes 2021) kept 90% coverage in every period,
and it paid with longer lists when drift was worst (4.73 diagnoses in 2017-19). Here we ask whether newer online
methods keep the coverage at a lower price:

  * Online ACI          : alpha_{t+1} = alpha_t + gamma (alpha - err_t), gamma = 0.02  (the pre-registered baseline)
  * Quantile tracking   : the "P" part of conformal PID control (Angelopoulos, Candes & Tibshirani, NeurIPS 2023):
                          update the score threshold directly, q_{t+1} = q_t + eta (err_t - alpha)
  * Conformal PI control: quantile tracking + a saturating integrator on the cumulative coverage error
  * DtACI               : dynamically-tuned ACI (Gibbs & Candes, JMLR 2024) - 8 ACI experts with different step sizes,
                          combined by exponential weights on the pinball loss, so the step size adapts to the drift.

Same model, same base certificate, same patient stream for every method (the static model trained on 2008-10,
as in experiment A). Step sizes of the new methods are chosen on the first evaluation period (2011-13) only;
2014-22 is the evaluation. MIMIC dates are shifted per patient, so the order WITHIN a 3-year period is random;
online methods can only exploit drift between periods. Aggregates only.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from .ddx_estimator import DropMaskingDDxEstimator
from .conformal_aci import AdaptiveConformalDDx
from .fairness import compute_population_weights
from .stats import clopper_pearson, MIN_N

ALPHA, FULL, WINDOW = 0.10, frozenset({1, 2, 3, 4}), 200


# ----------------------------------------------------------------------------- set construction helpers
def set_from_threshold(p, q):
    """LAC set {k : 1 - p_k <= q}; never empty (argmax fallback, as in the main certificate)."""
    s = np.where(1.0 - p <= q)[0]
    return s if len(s) else np.array([int(np.argmax(p))])


def beta_t(cal_scores, p, y):
    """Largest miscoverage level alpha at which y is still in the split-conformal set (DtACI's beta_t)."""
    n = len(cal_scores)
    return float(np.sum(cal_scores >= 1.0 - p[y]) / (n + 1))


def threshold_from_alpha(cal_scores, a):
    if a <= 0:
        return np.inf
    n = len(cal_scores)
    k = int(np.ceil((n + 1) * (1.0 - a)))
    if k < 1:
        return -np.inf
    return float(cal_scores[min(k, n) - 1])


# ----------------------------------------------------------------------------- online methods (stateful)
class OnlineACI:
    name = "Online ACI (pre-registered)"

    def __init__(self, cal, gamma=0.02):
        self.cal, self.g, self.a = cal, gamma, ALPHA

    def threshold(self):
        return threshold_from_alpha(self.cal, self.a)

    def update(self, err, p, y):
        self.a = float(np.clip(self.a + self.g * (ALPHA - err), 0.01, 0.5))


class QuantileTracker:
    name = "Quantile tracking (P control)"

    def __init__(self, cal, eta=0.02):
        self.q, self.eta = threshold_from_alpha(cal, ALPHA), eta

    def threshold(self):
        return self.q

    def update(self, err, p, y):
        self.q = float(np.clip(self.q + self.eta * (err - ALPHA), 0.0, 1.0))


class ConformalPI(QuantileTracker):
    """Quantile tracking + saturating integrator r_t(x) = K_I tan(x log t / (t C_sat)), Angelopoulos et al. 2023."""
    name = "Conformal PI control"

    def __init__(self, cal, eta=0.02, k_i=0.05, c_sat=5.0):
        super().__init__(cal, eta)
        self.k_i, self.c_sat, self.t, self.cum = k_i, c_sat, 0, 0.0

    def threshold(self):
        if self.t < 2:
            return self.q
        x = self.cum * np.log(self.t) / (self.t * self.c_sat)
        return float(np.clip(self.q + self.k_i * np.tan(np.clip(x, -1.4, 1.4)), 0.0, 1.0))

    def update(self, err, p, y):
        super().update(err, p, y)
        self.t += 1
        self.cum += err - ALPHA


class DtACI:
    """Gibbs & Candes (2024), Algorithm 1, with the deterministic weighted-mean output."""
    name = "DtACI (expert-weighted ACI)"

    def __init__(self, cal, gammas=(0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128), I=200):
        self.cal, self.g = cal, np.array(gammas)
        k = len(gammas)
        self.a = np.full(k, ALPHA)
        self.w = np.ones(k) / k
        self.sigma = 1.0 / (2 * I)
        self.eta = np.sqrt(3.0 / I) * np.sqrt((np.log(k * I) + 2) / ((1 - ALPHA) ** 2 * ALPHA ** 3))

    def alpha(self):
        return float(np.dot(self.w, self.a))

    def threshold(self):
        return threshold_from_alpha(self.cal, self.alpha())

    def update(self, err, p, y):
        b = beta_t(self.cal, p, y)
        loss = ALPHA * (b - self.a) - np.minimum(0.0, b - self.a)       # pinball loss of each expert
        w = self.w * np.exp(-self.eta * loss)
        w = w / w.sum()
        self.w = (1 - self.sigma) * w + self.sigma / len(w)
        err_i = (b < self.a).astype(float)
        self.a = self.a + self.g * (ALPHA - err_i)


# ----------------------------------------------------------------------------- experiment
def _row(cov, size, groups, **extra):
    k, n = int(cov.sum()), len(cov)
    lo, hi = clopper_pearson(k, n)
    worst = np.nan
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= MIN_N:
            worst = cov[m].mean() if np.isnan(worst) else min(worst, cov[m].mean())
    return {**extra, "n": n, "coverage": k / n, "ci_lo": lo, "ci_hi": hi, "mean_set_size": float(size.mean()),
            "worst_group_coverage": worst}


def stream(method_factory, cal, periods, data):
    """Run one online method through all evaluation periods in order (state carried across periods)."""
    m = method_factory(cal)
    out, all_cov = [], []
    for p in periods:
        P, y, g, order = data[p]
        cov, size = np.zeros(len(y)), np.zeros(len(y))
        for j in order:
            s = set_from_threshold(P[j], m.threshold())
            err = 0.0 if int(y[j]) in s else 1.0
            cov[j], size[j] = 1 - err, len(s)
            all_cov.append(1 - err)
            m.update(err, P[j], int(y[j]))
        out.append(_row(cov.astype(bool), size, g, period=p, method=m.name))
    c = np.array(all_cov)
    win = np.convolve(c, np.ones(WINDOW) / WINDOW, mode="valid")
    return out, {"method": m.name, "min_window_coverage": float(win.min()),
                 "share_windows_below_0.85": float((win < 0.85).mean())}


def run(mimic: pd.DataFrame, target_marginals: dict, seed: int = 0):
    rng = np.random.default_rng(seed)
    periods = sorted(mimic["anchor_year_group"].unique())
    by = {p: mimic[mimic.anchor_year_group == p] for p in periods}
    fo0 = by[periods[0]][by[periods[0]].is_fully_observed == 1]
    idx = rng.permutation(len(fo0)); cal0 = fo0.iloc[idx[: len(fo0) // 2]]
    train0 = by[periods[0]].drop(index=cal0.index)
    est = DropMaskingDDxEstimator(n_augmentations=4, random_state=seed).fit(
        train0, sample_weight=compute_population_weights(train0, target_marginals))
    enc = est.label_encoder
    Pc = est.predict_proba_subset(cal0, FULL)
    cal = AdaptiveConformalDDx(alpha=ALPHA).calibrate(Pc, enc.transform(cal0.syndrome_label)).cal_scores

    evp = periods[1:]
    data = {}
    for p in evp:
        ev = by[p][by[p].is_fully_observed == 1]
        data[p] = (est.predict_proba_subset(ev, FULL), enc.transform(ev.syndrome_label), ev["race3"].to_numpy(),
                   rng.permutation(len(ev)))

    # --- tune step sizes on the FIRST evaluation period only (smallest lists with coverage >= 0.89)
    tune_p = [evp[0]]
    tuning = []
    def pick(name, grid, factory):
        best = None
        for params in grid:
            r, _ = stream(lambda c: factory(c, **params), cal, tune_p, data)
            r = r[0]; tuning.append({"method": name, **params, "coverage": r["coverage"], "mean_set_size": r["mean_set_size"]})
            if r["coverage"] >= 0.89 and (best is None or r["mean_set_size"] < best[1]):
                best = (params, r["mean_set_size"])
        return best[0] if best else grid[0]

    eta_q = pick("Quantile tracking", [{"eta": e} for e in (0.005, 0.01, 0.02, 0.05)], QuantileTracker)
    pi_p = pick("Conformal PI", [{"eta": eta_q["eta"], "k_i": k, "c_sat": c} for k in (0.02, 0.05, 0.1) for c in (2.0, 5.0)],
                ConformalPI)

    methods = {
        "aci": lambda c: OnlineACI(c, 0.02),
        "qt": lambda c: QuantileTracker(c, **eta_q),
        "pi": lambda c: ConformalPI(c, **pi_p),
        "dtaci": lambda c: DtACI(c),
    }
    rows, local = [], []
    # static certificate for reference
    for p in evp:
        P, y, g, _ = data[p]
        q = threshold_from_alpha(cal, ALPHA)
        sets = [set_from_threshold(P[j], q) for j in range(len(y))]
        cov = np.array([int(y[j]) in sets[j] for j in range(len(y))]); size = np.array([len(s) for s in sets])
        rows.append(_row(cov, size, g, period=p, method="Static (no updates)"))
    for f in methods.values():
        r, l = stream(f, cal, evp, data)
        rows += r; local.append(l)
    tab = pd.DataFrame(rows)
    tab["tuning_period"] = tab.period == evp[0]
    return tab, pd.DataFrame(local), pd.DataFrame(tuning), {"quantile_tracking": eta_q, "conformal_pi": pi_p}


if __name__ == "__main__":
    import json, warnings
    warnings.filterwarnings("ignore")
    from .pipeline import Pipeline
    from .fairness import target_marginals_from
    HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    P = Pipeline(os.path.join(HERE, "data", "mimiciv_cohort.csv"), os.path.join(HERE, "data", "eicu_cohort.csv"),
                 os.environ.get("DDX_RESULTS", os.path.join(HERE, "results")))
    P.step_data()
    tm = target_marginals_from(P.eicu_all, P.train)
    tab, local, tuning, chosen = run(P.mimic, tm, seed=P.seed)
    out = os.environ.get("DDX_RESULTS", os.path.join(HERE, "results")); os.makedirs(out, exist_ok=True)
    tab.to_csv(os.path.join(out, "online_conformal.csv"), index=False)
    local.to_csv(os.path.join(out, "online_conformal_local.csv"), index=False)
    tuning.to_csv(os.path.join(out, "online_conformal_tuning.csv"), index=False)
    json.dump(chosen, open(os.path.join(out, "online_conformal_params.json"), "w"), indent=1)
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string(index=False)); print(local.round(3).to_string(index=False)); print(chosen)
