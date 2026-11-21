"""
Day-2 extensions, each tied to pre-registered predictions in PREREGISTRATION.md.

  A. temporal_recertification : does periodic relearning keep the guarantee valid as years pass?
  D. ipw_beyond_fully_observed : do conclusions survive reweighting the fully-observed subset to all stays?
  M. test_menus                : does the guarantee stay useful when some tests are unavailable?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from .ddx_estimator import DropMaskingDDxEstimator
from .conformal_aci import AdaptiveConformalDDx
from .bandit_stewardship import BUNDLE_COSTS, BUNDLE_NAMES, set_metrics
from .fairness import compute_population_weights
from .stats import clopper_pearson, MIN_N

ALPHA = 0.10
FULL = frozenset({1, 2, 3, 4})


def _cov_row(covered, size, top1, groups=None, **extra):
    k, n = int(covered.sum()), len(covered)
    lo, hi = clopper_pearson(k, n)
    row = {**extra, "n": n, "coverage": k / n, "ci_lo": lo, "ci_hi": hi, "within_target": lo <= 0.90 <= hi,
           "mean_set_size": float(np.mean(size)), "top1": float(np.mean(top1))}
    if groups is not None:
        worst = np.nan
        for g in np.unique(groups):
            m = groups == g
            if m.sum() >= MIN_N:
                worst = np.nanmin([worst, covered[m].mean()]) if not np.isnan(worst) else covered[m].mean()
        row["worst_group_coverage"] = worst
    return row


# --------------------------------------------------------------------------- A. temporal recertification
def temporal_recertification(mimic: pd.DataFrame, target_marginals: dict, seed: int = 0, gamma: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    periods = sorted(mimic["anchor_year_group"].unique())
    by = {p: mimic[mimic.anchor_year_group == p] for p in periods}

    def split_fo(d, frac=0.5):
        fo = d[d.is_fully_observed == 1]
        idx = rng.permutation(len(fo)); cut = int(frac * len(fo))
        return fo.iloc[idx[:cut]], fo.iloc[idx[cut:]]

    def fit(train_df):
        w = compute_population_weights(train_df, target_marginals)
        return DropMaskingDDxEstimator(n_augmentations=4, random_state=seed).fit(train_df, sample_weight=w)

    def probs(est, d):
        return est.predict_proba_subset(d, FULL)

    def ytrue(est, d):
        return est.label_encoder.transform(d["syndrome_label"])

    # base model on the first period, minus a fully-observed calibration holdout
    p0 = periods[0]
    cal0, _ = split_fo(by[p0])
    est0 = fit(by[p0].drop(index=cal0.index))
    static = AdaptiveConformalDDx(alpha=ALPHA).calibrate(probs(est0, cal0), ytrue(est0, cal0))

    rows, prev_fo_all = [], cal0
    retrain_pool = by[p0]
    aci_alpha = ALPHA
    for t, p in enumerate(periods[1:], start=1):
        ev = by[p][by[p].is_fully_observed == 1]
        if len(ev) < MIN_N:
            continue
        g = ev["race3"].to_numpy()
        P0, y0 = probs(est0, ev), ytrue(est0, ev)

        # 1. static
        m = set_metrics(P0, y0, static)
        rows.append(_cov_row(m["covered"], m["size"], m["top1_hit"], g, period=p, strategy="Static"))

        # 2. rolling recalibration on the previous period's fully-observed labelled patients
        rr = AdaptiveConformalDDx(alpha=ALPHA).calibrate(probs(est0, prev_fo_all), ytrue(est0, prev_fo_all))
        m = set_metrics(P0, y0, rr)
        rows.append(_cov_row(m["covered"], m["size"], m["top1_hit"], g, period=p, strategy="Rolling recalibration"))

        # 3. recalibration + periodic retraining: retrain on everything before, holding out half of the
        #    previous period's fully-observed patients as the (exchangeable) calibration set
        cal_prev, _ = split_fo(retrain_pool[retrain_pool.anchor_year_group == periods[t - 1]])
        est_t = fit(retrain_pool.drop(index=cal_prev.index))
        rc = AdaptiveConformalDDx(alpha=ALPHA).calibrate(probs(est_t, cal_prev), ytrue(est_t, cal_prev))
        Pt, yt = probs(est_t, ev), ytrue(est_t, ev)
        m = set_metrics(Pt, yt, rc)
        rows.append(_cov_row(m["covered"], m["size"], m["top1_hit"], g, period=p, strategy="Recalibrate + retrain"))

        # 4. online ACI streaming through the period (static model), alpha carried across periods
        order = rng.permutation(len(ev))
        cov, size = np.zeros(len(ev)), np.zeros(len(ev))
        for j in order:
            s = static.predict_set(P0[j], aci_alpha)
            err = 0.0 if int(y0[j]) in s else 1.0
            cov[j], size[j] = 1 - err, len(s)
            aci_alpha = float(np.clip(aci_alpha + gamma * (ALPHA - err), 0.01, 0.5))
        rows.append(_cov_row(cov.astype(bool), size, (P0.argmax(1) == y0), g, period=p, strategy="Online ACI",
                             final_alpha=aci_alpha))

        prev_fo_all = ev
        retrain_pool = pd.concat([retrain_pool, by[p]])
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- D. IPW beyond fully observed
PROPENSITY_FEATURES = ["age", "gender_num", "heart_rate", "sbp", "resp_rate", "spo2", "temp_f"]


def ipw_weights(all_stays: pd.DataFrame, seed: int = 0, clip_q: float = 0.99) -> tuple[np.ndarray, dict]:
    """Weights for the fully-observed rows of `all_stays` (in order): 1 / P(fully observed | covariates), normalised."""
    X = all_stays[PROPENSITY_FEATURES].to_numpy(float)
    race = pd.get_dummies(all_stays["race3"]).to_numpy(float)
    yr = pd.factorize(all_stays["anchor_year_group"])[0][:, None].astype(float)
    X = np.hstack([X, race, yr])
    r = all_stays["is_fully_observed"].to_numpy()
    p = np.zeros(len(r))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, r):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=4, random_state=seed)
        clf.fit(X[tr], r[tr]); p[te] = clf.predict_proba(X[te])[:, 1]
    pf = np.clip(p[r == 1], 0.02, 1.0)
    w = 1.0 / pf
    w = np.minimum(w, np.quantile(w, clip_q))
    w = w / w.mean()
    ess = w.sum() ** 2 / (w ** 2).sum()
    from sklearn.metrics import roc_auc_score
    return w, {"propensity_auc": float(roc_auc_score(r, p)), "ess": float(ess), "n_fully_observed": int(r.sum()),
               "n_all": len(r), "max_weight": float(w.max())}


def weighted_policy_table(roll_T: dict, conf_pc: dict, yT: np.ndarray, w: np.ndarray, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(yT), size=(n_boot, len(yT)))
    rows = []
    for name, r in roll_T.items():
        m = set_metrics(r["probs"], yT, conf_pc[name])
        cov = m["covered"].astype(float)
        bw = w[idx]; bc = (cov[idx] * bw).sum(1) / bw.sum(1)
        rows.append({"policy": name,
                     "top1_unw": m["top1_hit"].mean(), "top1_ipw": np.average(m["top1_hit"], weights=w),
                     "top3_unw": m["top3_hit"].mean(), "top3_ipw": np.average(m["top3_hit"], weights=w),
                     "cost_unw": r["cost"].mean(), "cost_ipw": np.average(r["cost"], weights=w),
                     "coverage_unw": cov.mean(), "coverage_ipw": np.average(cov, weights=w),
                     "coverage_ipw_lo": np.percentile(bc, 2.5), "coverage_ipw_hi": np.percentile(bc, 97.5),
                     "set_size_unw": m["size"].mean(), "set_size_ipw": np.average(m["size"], weights=w)})
    return pd.DataFrame(rows).set_index("policy")


def weighted_label_mix(labels_fo: pd.Series, labels_all: pd.Series, w: np.ndarray) -> pd.DataFrame:
    unw = labels_fo.value_counts(normalize=True)
    ipw = pd.Series(w, index=labels_fo.index).groupby(labels_fo).sum(); ipw = ipw / ipw.sum()
    return pd.DataFrame({"all_stays": labels_all.value_counts(normalize=True), "fully_obs_unweighted": unw,
                         "fully_obs_ipw": ipw}).fillna(0).round(3)


# --------------------------------------------------------------------------- M. low-resource test menus
MENUS = {
    "Full (all 4 bundles)": FULL,
    "No Gas/Lactate (no ABG)": frozenset({1, 3, 4}),
    "No Cardiac/Hepatic (no troponin)": frozenset({1, 2, 4}),
    "Point-of-care (Chem/Heme + Gas/Lactate)": frozenset({1, 2}),
    "Chem/Heme only": frozenset({1}),
    "Vitals only": frozenset(),
}


def test_menus(cB, yB, cT, yT, groups_T, labels_T, classes) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, per_label = [], []
    for name, S in MENUS.items():
        conf = AdaptiveConformalDDx(alpha=ALPHA).calibrate(cB.probs[S], yB)     # recalibrated for this menu
        m = set_metrics(cT.probs[S], yT, conf)
        rows.append(_cov_row(m["covered"], m["size"], m["top1_hit"], groups_T, menu=name,
                             menu_cost=sum(BUNDLE_COSTS[b] for b in S), top3=float(m["top3_hit"].mean()),
                             p_size_le3=m["p_size_le3"]))
        for lab in np.unique(labels_T):
            msk = labels_T == lab
            per_label.append({"menu": name, "true_syndrome": lab, "n": int(msk.sum()),
                              "mean_set_size": float(m["size"][msk].mean()), "coverage": float(m["covered"][msk].mean())})
    tab = pd.DataFrame(rows).set_index("menu")
    pl = pd.DataFrame(per_label)
    full = pl[pl.menu == "Full (all 4 bundles)"].set_index("true_syndrome")["mean_set_size"]
    pl["size_increase_vs_full"] = pl.apply(lambda r: r["mean_set_size"] - full.get(r["true_syndrome"], np.nan), axis=1)
    return tab, pl
