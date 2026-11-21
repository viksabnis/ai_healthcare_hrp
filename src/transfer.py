"""
Transfer-and-Recertify: making a MIMIC-trained diagnostic safe at a new site / population.

Post-review rewrite
  * shift_scores: GBM two-sample tests that SEPARATE value shift from missingness shift, plus the
    most-shifted individual features (the old LR on nan->0 was a missingness detector).
  * prior_shift_report: raw vs EM-adjusted vs ORACLE-prior posteriors, so EM failure is visible, not hidden.
  * Monitors: two-sided CUSUM on several per-patient statistics (set size, singleton rate, max-prob,
    entropy, 'Other' mass). Over-confident shift SHRINKS sets — a one-sided set-growth monitor is blind to it.
  * label_budget_curve: FIXED held-out evaluation split per seed; calibration cases are selected from a
    separate pool. (Previously each strategy was scored on its own complement — invalid.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .fairness import MondrianConformalDDx
from .stats import clopper_pearson, MIN_N


# --------------------------------------------------------------------------- 0 labels: is this a new population?
def _gbm_auc(X, y, seed=0):
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def shift_scores(src: pd.DataFrame, tgt: pd.DataFrame, features: list[str], seed: int = 0) -> dict:
    """
    Classifier two-sample AUC (0.5 = indistinguishable) under three views:
      values_native  : raw values, NaN handled natively by the GBM (missingness + values)
      missingness    : binary 'is missing' indicators only
      values_imputed : median-imputed values, no indicators (physiology only)
    plus per-feature univariate AUC on jointly non-missing values (top shifted features).
    """
    S, T = src[features].to_numpy(float), tgt[features].to_numpy(float)
    X, y = np.vstack([S, T]), np.r_[np.zeros(len(S)), np.ones(len(T))]
    med = np.nanmedian(X, axis=0)
    X_imp = np.where(np.isnan(X), med, X)
    out = {"values_native": _gbm_auc(X, y, seed),
           "missingness": _gbm_auc(np.isnan(X).astype(float), y, seed),
           "values_imputed": _gbm_auc(X_imp, y, seed)}
    # physiology only: features < 5 % missing at BOTH sites, complete rows only (no imputation artefacts)
    keep = [j for j in range(len(features)) if np.isnan(S[:, j]).mean() < 0.05 and np.isnan(T[:, j]).mean() < 0.05]
    Xc = X[:, keep]; rows_ok = ~np.isnan(Xc).any(axis=1)
    out["values_complete_features"] = _gbm_auc(Xc[rows_ok], y[rows_ok], seed)
    out["complete_features_used"] = [features[j] for j in keep]
    rows = []
    for j, f in enumerate(features):
        a, b = S[:, j], T[:, j]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        if len(a) > 20 and len(b) > 20:
            auc = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
            rows.append({"feature": f, "auc": auc, "abs_shift": abs(auc - 0.5),
                         "src_median": np.median(a), "tgt_median": np.median(b),
                         "src_missing": float(np.isnan(S[:, j]).mean()), "tgt_missing": float(np.isnan(T[:, j]).mean())})
    out["per_feature"] = pd.DataFrame(rows).sort_values("abs_shift", ascending=False).reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- 0 labels: label shift
def prior_adaptation_em(probs, train_priors, n_iter=100, tol=1e-6, max_ratio=5.0):
    """Saerens et al. (2002) EM with bounded prior ratios. Returns (priors, adjusted posteriors, n_at_bound)."""
    pri = train_priors.copy()
    lo, hi = train_priors / max_ratio, np.minimum(1.0, train_priors * max_ratio)
    for _ in range(n_iter):
        w = probs * (pri / train_priors)
        new = np.clip((w / w.sum(1, keepdims=True)).mean(0), lo, hi)
        new = new / new.sum()
        if np.abs(new - pri).max() < tol:
            pri = new; break
        pri = new
    w = probs * (pri / train_priors)
    at_bound = int(np.sum(np.isclose(pri, lo, rtol=0.05) | np.isclose(pri, hi, rtol=0.05)))
    return pri, w / w.sum(1, keepdims=True), at_bound


def reweight_priors(probs, train_priors, new_priors):
    w = probs * (new_priors / train_priors)
    return w / w.sum(1, keepdims=True)


# --------------------------------------------------------------------------- 0 labels: monitors
class TwoSidedCUSUM:
    """Page's CUSUM in both directions on a standardised statistic. Alarm when either side exceeds h."""

    def __init__(self, ref: np.ndarray, k: float = 0.5, h: float = 8.0):
        self.mu, self.sd = float(np.mean(ref)), float(np.std(ref) + 1e-9)
        self.k, self.h = k, h

    def run(self, x: np.ndarray) -> dict:
        z = (np.asarray(x, float) - self.mu) / self.sd
        up = dn = 0.0
        up_t, dn_t = [], []
        first = None
        for t, v in enumerate(z):
            up = max(0.0, up + v - self.k); dn = max(0.0, dn - v - self.k)
            up_t.append(up); dn_t.append(dn)
            if first is None and (up > self.h or dn > self.h):
                first = (t, "up" if up > self.h else "down")
        return {"up": np.array(up_t), "down": np.array(dn_t), "first_alarm": first}


def monitor_statistics(probs: np.ndarray, conformal, other_idx: int | None) -> pd.DataFrame:
    sets = [conformal.predict_set(p) for p in probs]
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-9, 1)), axis=1)
    return pd.DataFrame({
        "set_size": [len(s) for s in sets],
        "singleton": [float(len(s) == 1) for s in sets],
        "max_prob": probs.max(1),
        "entropy": ent,
        "other_mass": probs[:, other_idx] if other_idx is not None else 0.0,
    })


def run_monitors(ref_probs, stream_probs, change_point: int, conformal, other_idx, k=0.5, h=8.0) -> pd.DataFrame:
    """Reference stats from in-distribution data; stream = [in-distribution ..., change_point, shifted ...]."""
    ref = monitor_statistics(ref_probs, conformal, other_idx)
    stream = monitor_statistics(stream_probs, conformal, other_idx)
    rows = []
    for col in ref.columns:
        r = TwoSidedCUSUM(ref[col].to_numpy(), k=k, h=h).run(stream[col].to_numpy())
        fa = r["first_alarm"]
        rows.append({"statistic": col,
                     "ref_mean": ref[col].mean(), "shifted_mean": stream[col].iloc[change_point:].mean(),
                     "first_alarm_t": None if fa is None else fa[0],
                     "direction": None if fa is None else fa[1],
                     "false_alarm": fa is not None and fa[0] < change_point,
                     "delay_after_change": None if fa is None or fa[0] < change_point else fa[0] - change_point})
    return pd.DataFrame(rows).set_index("statistic"), stream


# --------------------------------------------------------------------------- ~10^2 labels: recertify
def recertify(cal_probs, y_cal, groups, alpha=0.10, min_group_n=MIN_N, weights=None) -> MondrianConformalDDx:
    return MondrianConformalDDx(alpha=alpha, min_group_n=min_group_n).calibrate(cal_probs, y_cal, groups, weights)


def select_calibration_cases(probs, groups, budget, strategy, rng):
    """
    random         : i.i.d. sample from the pool                         (valid guarantee)
    group_balanced : equal quota per group, random within group           (valid per-group guarantee)
    uncertainty    : highest entropy first — deterministic                (INVALID: breaks exchangeability)
    hybrid         : group quota filled by entropy                        (INVALID)
    """
    n = len(probs); budget = min(budget, n)
    if strategy == "random":
        return rng.choice(n, size=budget, replace=False)
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-9, 1)), axis=1)
    if strategy == "uncertainty":
        return np.argsort(-ent)[:budget]
    uniq = np.unique(groups)
    quota = {g: budget // len(uniq) for g in uniq}
    for g in rng.permutation(uniq)[: budget - sum(quota.values())]:
        quota[g] += 1
    chosen = []
    for g in uniq:
        idx = np.where(groups == g)[0]; k = min(quota[g], len(idx))
        chosen.extend(rng.choice(idx, size=k, replace=False) if strategy == "group_balanced" else idx[np.argsort(-ent[idx])[:k]])
    chosen = list(dict.fromkeys(chosen))
    if len(chosen) < budget:
        rest = np.setdiff1d(np.arange(n), chosen)
        chosen.extend(rng.choice(rest, size=budget - len(chosen), replace=False))
    return np.array(chosen)


def label_budget_curve(probs, y, groups, budgets=(0, 25, 50, 100, 200, 400),
                       strategies=("random", "group_balanced", "uncertainty", "hybrid"),
                       alpha=0.10, n_seeds=10, eval_frac=0.4, source_conformal=None, seed=0) -> pd.DataFrame:
    """
    Per seed: a stratified held-out EVAL split (fixed across strategies and budgets) and a separate POOL.
    For each strategy x budget, label `budget` pool cases, recertify, and evaluate on the SAME eval split.
    budget=0 evaluates the unchanged source-site certificate. Seeds vary the eval/pool split, so even the
    deterministic strategies get a spread.
    """
    rows = []
    n = len(y)
    for s in range(n_seeds):
        rng = np.random.default_rng(seed + s)
        eval_idx = np.concatenate([rng.choice(np.where(groups == g)[0], size=int(round(eval_frac * (groups == g).sum())), replace=False)
                                   for g in np.unique(groups)])
        pool = np.setdiff1d(np.arange(n), eval_idx)

        def score(conf, strategy, b):
            for g in np.unique(groups[eval_idx]):
                idx = eval_idx[groups[eval_idx] == g]
                sets = [conf.predict_set(probs[i], g) if isinstance(conf, MondrianConformalDDx) else conf.predict_set(probs[i]) for i in idx]
                k = int(sum(int(y[i]) in sets[j] for j, i in enumerate(idx)))
                lo, hi = clopper_pearson(k, len(idx))
                rows.append({"seed": s, "strategy": strategy, "budget": b, "group": g, "n_eval": len(idx),
                             "coverage": k / len(idx), "ci_lo": lo, "ci_hi": hi,
                             "set_size": float(np.mean([len(x) for x in sets]))})

        for strategy in strategies:
            for b in budgets:
                if b == 0:
                    if source_conformal is not None:
                        score(source_conformal, strategy, 0)
                    continue
                if b > len(pool):
                    continue
                sel = pool[select_calibration_cases(probs[pool], groups[pool], b, strategy, rng)]
                score(recertify(probs[sel], y[sel], groups[sel], alpha=alpha), strategy, b)
    return pd.DataFrame(rows)


def summarise_budget_curve(curve: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    """Worst reportable group (n_eval >= min_n) per strategy x budget, averaged over seeds, with spread."""
    rep = curve[curve["n_eval"] >= min_n]
    per_seed = (rep.groupby(["strategy", "budget", "seed"])
                .apply(lambda d: pd.Series({"worst_group_cov": d["coverage"].min(),
                                            "mean_cov": np.average(d["coverage"], weights=d["n_eval"]),
                                            "mean_size": np.average(d["set_size"], weights=d["n_eval"])}))
                .reset_index())
    return (per_seed.groupby(["strategy", "budget"])
            .agg(worst_mean=("worst_group_cov", "mean"), worst_p10=("worst_group_cov", lambda x: np.percentile(x, 10)),
                 worst_p90=("worst_group_cov", lambda x: np.percentile(x, 90)),
                 mean_cov=("mean_cov", "mean"), mean_size=("mean_size", "mean"))
            .reset_index())
