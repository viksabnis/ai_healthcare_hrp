"""
Explainability layer (Day 1), designed around the course's three criteria:
  faithful to the DATA, faithful to the ALGORITHM, useful to the USER.

A. Bundle Shapley — exact Shapley value of each of the 4 lab bundles for each patient.
   The drop-masking estimator is a surrogate trained under random bundle removal (Covert, Lundberg & Lee,
   JMLR 2021), and SubsetProbCache already holds predictions for all 2^4 = 16 coalitions, so values are exact.
   Value function (label-free, what the clinician experiences): v(S) = |C(vitals + S)|, the conformal set size.
   phi_b < 0 means bundle b NARROWS the differential.

   Note: per-patient phi needs every bundle's real value, so it is a RETROSPECTIVE explanation
   ("which test mattered for this patient"). Group-average phi is available PROSPECTIVELY and is what the
   usefulness test turns into an ordering policy.

C. Site-shift Shapley — after Wu, Wu & Zou (2111.08168). Players are variable groups; v(S) is the coverage of the
   full-bundle certificate on MIMIC test patients REWEIGHTED to look like eICU on the variables in S only.
   Total gap = sum of group contributions (covariate shift) + residual (shift no reweighting of MIMIC can
   reproduce: label definitions, concept shift, unmeasured differences).
"""
from __future__ import annotations

from itertools import combinations, permutations
from math import factorial

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from .bandit_stewardship import BUNDLE_COSTS, BUNDLE_NAMES, ALL_SUBSETS, rollout, set_metrics

BUNDLES = [1, 2, 3, 4]


# --------------------------------------------------------------------------- generic exact Shapley
def exact_shapley(value: dict, players: list) -> dict:
    """value: {frozenset(S): array (n,)} for every coalition S. Returns {player: array (n,)}."""
    n = len(players)
    phi = {p: 0.0 for p in players}
    for p in players:
        others = [q for q in players if q != p]
        for r in range(n):
            w = factorial(r) * factorial(n - r - 1) / factorial(n)
            for S in combinations(others, r):
                S = frozenset(S)
                phi[p] = phi[p] + w * (value[S | {p}] - value[S])
    return phi


# --------------------------------------------------------------------------- A. bundle Shapley
def coalition_values(cache, conformal, y=None) -> dict:
    """Per-patient values for every coalition: set size (label-free), and P(true) / top-1 if labels given."""
    out = {"size": {}, "ptrue": {}, "top1": {}}
    for S in ALL_SUBSETS:
        P = cache.probs[S]
        out["size"][S] = np.array([len(conformal.predict_set(p)) for p in P], dtype=float)
        if y is not None:
            out["ptrue"][S] = P[np.arange(len(y)), y]
            out["top1"][S] = (P.argmax(1) == y).astype(float)
    return out


def bundle_shapley(cache, conformal, y=None) -> tuple[pd.DataFrame, dict]:
    vals = coalition_values(cache, conformal, y)
    phi = exact_shapley(vals["size"], BUNDLES)
    df = pd.DataFrame({f"phi_{BUNDLE_NAMES[b]}": phi[b] for b in BUNDLES})
    full, empty = frozenset(BUNDLES), frozenset()
    eff_err = np.abs(sum(phi[b] for b in BUNDLES) - (vals["size"][full] - vals["size"][empty])).max()
    return df, {"values": vals, "phi": phi, "efficiency_max_abs_error": float(eff_err)}


def summarise_bundle_shapley(phi_df: pd.DataFrame, groups: pd.Series | None = None, label: str = "") -> pd.DataFrame:
    """Mean narrowing (−phi, set-size units) and narrowing per $100, overall or by group."""
    d = -phi_df.copy()
    d.columns = [c.replace("phi_", "") for c in d.columns]
    if groups is None:
        m = d.mean().to_frame("narrowing").T
        m.index = [label or "all"]
    else:
        m = d.groupby(groups.values).mean()
    rows = []
    for g, r in m.iterrows():
        for b in BUNDLES:
            nm = BUNDLE_NAMES[b]
            rows.append({"group": g, "bundle": nm, "cost": BUNDLE_COSTS[b], "mean_narrowing": r[nm],
                         "narrowing_per_100usd": 100 * r[nm] / BUNDLE_COSTS[b]})
    return pd.DataFrame(rows)


# ---- criterion 1: faithful to the DATA  (label-free attribution -> label-dependent outcome)
def insertion_curves(vals: dict, phi: dict, n_patients: int) -> pd.DataFrame:
    """
    Reveal bundles one at a time in (i) Shapley order (most narrowing first), (ii) reverse order,
    (iii) the expectation over ALL 24 orders (= random). Track P(true syndrome) and top-1 — quantities the
    label-free attribution never saw — using the patients' REAL lab values (fully observed, nothing imputed).
    """
    order_shap = np.argsort(np.vstack([phi[b] for b in BUNDLES]).T, axis=1)   # most negative phi first
    rows = []
    for metric in ["ptrue", "top1"]:
        V = vals[metric]
        def curve(orders):
            res = np.zeros(5)
            for i in range(n_patients):
                S = frozenset()
                res[0] += V[S][i]
                for k, j in enumerate(orders[i]):
                    S = S | {BUNDLES[j]}
                    res[k + 1] += V[S][i]
            return res / n_patients
        c_shap = curve(order_shap)
        c_rev = curve(order_shap[:, ::-1])
        all_perm = list(permutations(range(4)))
        c_rand = np.mean([curve(np.tile(np.array(p), (n_patients, 1))) for p in all_perm], axis=0)
        for name, c in [("Shapley order", c_shap), ("random order (mean of 24)", c_rand), ("reverse Shapley order", c_rev)]:
            for k in range(5):
                rows.append({"metric": metric, "order": name, "bundles_revealed": k, "value": c[k]})
    return pd.DataFrame(rows)


def area_under_insertion(curves: pd.DataFrame) -> pd.DataFrame:
    """Mean over k=1..3 (k=0 and k=4 are identical for every order)."""
    mid = curves[curves.bundles_revealed.between(1, 3)]
    return mid.groupby(["metric", "order"])["value"].mean().unstack("order")


# ---- criterion 2: faithful to the ALGORITHM  (exactness + model-randomisation sanity check)
def randomisation_check(phi_real: pd.DataFrame, phi_rand: pd.DataFrame) -> dict:
    """Adebayo et al. (2018): explanations of a label-permuted model should NOT resemble the real ones."""
    per_patient = [spearmanr(phi_real.iloc[i], phi_rand.iloc[i]).correlation for i in range(len(phi_real))]
    per_patient = np.array([c for c in per_patient if np.isfinite(c)])
    return {"mean_abs_phi_real": float(phi_real.abs().values.mean()),
            "mean_abs_phi_randomised": float(phi_rand.abs().values.mean()),
            "per_patient_rank_corr_median": float(np.median(per_patient)) if len(per_patient) else float("nan"),
            "global_rank_real": list(phi_real.mean().sort_values().index.str.replace("phi_", "")),
            "global_rank_randomised": list(phi_rand.mean().sort_values().index.str.replace("phi_", ""))}


# ---- criterion 3: useful to the USER  (prospective policy + actionability)
def policy_shapley_per_dollar(ranking_by_group: dict, group_of_row, conformal, k: int):
    """Order bundles by the patient's GROUP-average narrowing per dollar (prospectively available); stop at |C|<=k."""
    def f(i, p, act):
        if len(conformal.predict_set(p)) <= k:
            return 0
        rank = ranking_by_group.get(group_of_row[i], ranking_by_group["__all__"])
        return next((b for b in rank if b not in act), 0)
    return f


def rankings_from_summary(summary: pd.DataFrame) -> dict:
    name_to_id = {v: k for k, v in BUNDLE_NAMES.items()}
    out = {}
    for g, d in summary.groupby("group"):
        out[g] = [name_to_id[b] for b in d.sort_values("narrowing_per_100usd", ascending=False)["bundle"]]
    return out


def actionability(vals: dict, phi: dict, n: int) -> dict:
    """
    How often is the top-attributed bundle the single bundle that, added to vitals alone, changes the
    top-1 call to the correct one — compared with a randomly chosen bundle?
    """
    top = np.argmin(np.vstack([phi[b] for b in BUNDLES]).T, axis=1)
    base = vals["top1"][frozenset()]
    single = np.vstack([vals["top1"][frozenset({b})] for b in BUNDLES]).T          # (n, 4)
    fixes = (single == 1) & (base[:, None] == 0)
    return {"p_top_bundle_fixes_top1": float(fixes[np.arange(n), top].mean()),
            "p_random_bundle_fixes_top1": float(fixes.mean()),
            "p_any_single_bundle_fixes_top1": float(fixes.any(axis=1).mean())}


# --------------------------------------------------------------------------- C. site-shift Shapley
FEATURE_GROUPS = {
    "Demographics": ["age", "gender_num"],
    "Vitals": ["heart_rate", "sbp", "resp_rate", "spo2", "temp_f"],
    "Chem/Heme": ["b1_wbc", "b1_hemoglobin", "b1_platelets", "b1_sodium", "b1_potassium", "b1_creatinine", "b1_bun"],
    "Gas/Lactate": ["b2_lactate", "b2_ph_abg", "b2_pco2"],
    "Cardiac/Hepatic": ["b3_troponin_t", "b3_bilirubin", "b3_ast", "b3_inr"],
    "Metabolic/GI": ["b4_albumin", "b4_lipase", "b4_bicarbonate"],
}


def _crossfit_density_ratio(Xs, Xt, seed=0, clip=20.0):
    """w(x) = p_t(x)/p_s(x) for SOURCE rows via a cross-fitted domain classifier (NaN handled natively)."""
    X = np.vstack([Xs, Xt]); d = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    p = np.zeros(len(X))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, d):
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_depth=4, random_state=seed)
        clf.fit(X[tr], d[tr]); p[te] = clf.predict_proba(X[te])[:, 1]
    ps = np.clip(p[: len(Xs)], 1e-3, 1 - 1e-3)
    w = ps / (1 - ps) * (len(Xs) / len(Xt))
    w = np.clip(w, 0, clip)
    return w / w.mean()


def site_shift_shapley(src: pd.DataFrame, tgt: pd.DataFrame, covered_src: np.ndarray, covered_tgt: np.ndarray,
                       groups: dict = FEATURE_GROUPS, n_boot: int = 500, seed: int = 0) -> dict:
    players = list(groups)
    v, weights = {}, {}
    for r in range(len(players) + 1):
        for S in combinations(players, r):
            S = frozenset(S)
            if not S:
                w = np.ones(len(src))
            else:
                cols = [c for g in S for c in groups[g]]
                w = _crossfit_density_ratio(src[cols].to_numpy(float), tgt[cols].to_numpy(float), seed=seed)
            weights[S] = w
            v[S] = float(np.average(covered_src, weights=w))
    phi = exact_shapley({S: np.array([x]) for S, x in v.items()}, players)
    phi = {p: float(phi[p][0]) for p in players}
    total_gap = float(covered_tgt.mean() - covered_src.mean())
    explained = float(v[frozenset(players)] - v[frozenset()])
    # bootstrap over source patients (weights held fixed) for the sampling variability of each contribution
    rng = np.random.default_rng(seed)
    boots = {p: [] for p in players}
    for _ in range(n_boot):
        idx = rng.integers(0, len(src), len(src))
        vb = {S: np.array([np.average(covered_src[idx], weights=w[idx])]) for S, w in weights.items()}
        pb = exact_shapley(vb, players)
        for p in players:
            boots[p].append(pb[p][0])
    tab = pd.DataFrame([{"group": p, "contribution": phi[p], "ci_lo": np.percentile(boots[p], 2.5),
                         "ci_hi": np.percentile(boots[p], 97.5)} for p in players]).sort_values("contribution")
    return {"table": tab, "total_gap": total_gap, "explained_by_covariates": explained,
            "residual": total_gap - explained, "v_empty": v[frozenset()], "v_all": v[frozenset(players)],
            "efficiency_error": abs(sum(phi.values()) - explained),
            "max_weight": float(max(w.max() for w in weights.values()))}
