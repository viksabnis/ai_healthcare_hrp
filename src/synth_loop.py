"""
C — Failure-driven synthesis loop with a REAL-data referee (pre-registered as C1–C3 in PREREGISTRATION.md).

Runs in the separate Python 3.11 environment (Synthcity). Reads the local cohort CSV, writes AGGREGATES ONLY to
results/. Synthetic data and generators are kept in memory and never written to disk (derived from credentialed data).

Roles of the splits (same as the main pipeline):
  train  — base training set (all stays)          ; generators are fit on its fully-observed slice rows
  A      — validation: find the worst slices        (real)
  B      — calibration of the certificate          (real, ALWAYS — except the C3 demonstration)
  test   — referee                                  (real, held out)

Arms, each run for 3 rounds x 3 seeds:
  none        — no augmentation
  oversample  — duplicate the real slice rows (no generator)  <- the baseline synthesis must beat
  tvae, ctgan — Synthcity generators fit on the real slice rows, conditional on the syndrome label
Each round re-identifies the worst slices on A using the current model (the "learning loop").
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from src.pipeline import Pipeline                       # noqa: E402
from src.ddx_estimator import DropMaskingDDxEstimator    # noqa: E402
from src.conformal_aci import AdaptiveConformalDDx       # noqa: E402
from src.bandit_stewardship import set_metrics           # noqa: E402
from src.fairness import compute_population_weights      # noqa: E402
from src.stats import clopper_pearson                    # noqa: E402

ALPHA, FULL = 0.10, frozenset({1, 2, 3, 4})
N_ROUNDS, SEEDS, N_WORST, MULT = 3, (0, 1, 2), 2, 2.0
MIN_SLICE = 30


def slice_key(df: pd.DataFrame) -> pd.Series:
    age2 = np.where(df["age"] >= 65, "65+", "<65")
    return df["race3"].astype(str) + "|" + df["sex"].astype(str) + "|" + age2


def fit_estimator(train_df, target_marginals, seed):
    w = compute_population_weights(train_df, target_marginals)
    return DropMaskingDDxEstimator(n_augmentations=4, random_state=seed).fit(train_df, sample_weight=w)


def certify(est, cal_df):
    y = est.label_encoder.transform(cal_df["syndrome_label"])
    return AdaptiveConformalDDx(alpha=ALPHA).calibrate(est.predict_proba_subset(cal_df, FULL), y)


def evaluate(est, conf, df, keys, target_slices=None):
    y = est.label_encoder.transform(df["syndrome_label"])
    m = set_metrics(est.predict_proba_subset(df, FULL), y, conf)
    out = {"coverage": m["coverage"], "mean_set_size": m["mean_set_size"], "top1": float(m["top1_hit"].mean())}
    per = pd.DataFrame({"slice": keys.values, "cov": m["covered"], "size": m["size"]}).groupby("slice").agg(
        n=("cov", "size"), coverage=("cov", "mean"), set_size=("size", "mean"))
    if target_slices is not None:
        sel = per.loc[per.index.intersection(target_slices)]
        k = int((sel.coverage * sel.n).round().sum()); n = int(sel.n.sum())
        lo, hi = clopper_pearson(k, n) if n else (np.nan, np.nan)
        out.update({"target_n": n, "target_coverage": k / n if n else np.nan, "target_ci_lo": lo, "target_ci_hi": hi,
                    "target_set_size": float(np.average(sel.set_size, weights=sel.n)) if n else np.nan})
    return out, per


def worst_slices(per: pd.DataFrame, k=N_WORST):
    ok = per[per.n >= MIN_SLICE]
    return list(ok.sort_values(["coverage", "set_size"], ascending=[True, False]).index[:k])


# --------------------------------------------------------------------------- generators
def make_generator(kind, seed):
    from synthcity.plugins import Plugins
    if kind == "tvae":
        return Plugins().get("tvae", n_iter=300, random_state=seed)
    if kind == "ctgan":
        return Plugins().get("ctgan", n_iter=300, random_state=seed)
    raise ValueError(kind)


def synthesize(real_rows: pd.DataFrame, feature_cols, kind, n, seed):
    """Fit a generator on real slice rows (median-imputed + missingness flags + label code); return n synthetic rows."""
    from synthcity.plugins.core.dataloader import GenericDataLoader
    X = real_rows[feature_cols].copy()
    miss_cols = [c for c in feature_cols if X[c].isna().any()]
    for c in miss_cols:
        X[f"m__{c}"] = X[c].isna().astype(int)
        X[c] = X[c].fillna(X[c].median() if X[c].notna().any() else 0.0)
    labels = pd.Categorical(real_rows["syndrome_label"])
    X["label_code"] = labels.codes
    gen = make_generator(kind, seed)
    gen.fit(GenericDataLoader(X))
    S = gen.generate(count=int(n)).dataframe()
    for c in miss_cols:
        S.loc[S[f"m__{c}"].round().astype(int) == 1, c] = np.nan
    codes = S["label_code"].round().clip(0, len(labels.categories) - 1).astype(int)
    out = S[feature_cols].copy()
    out["syndrome_label"] = labels.categories[codes]
    out["gender_num"] = out["gender_num"].round().clip(0, 1)
    for col in ["race3", "sex", "age_band", "race_grp", "group", "anchor_year_group", "slice"]:
        out[col] = real_rows[col].iloc[0] if col in real_rows else None
    out["is_fully_observed"] = 1
    out["is_aug"] = True
    return out


def augment(train, slices, arm, feature_cols, seed):
    """Generators / oversampling always draw from ORIGINAL real rows only (never from earlier augmentations)."""
    rng = np.random.default_rng(seed)
    extra = []
    for s in slices:
        rows = train[(train["slice"] == s) & (train.is_fully_observed == 1) & (~train["is_aug"])]
        if len(rows) < 20:
            continue
        n = int(MULT * len(rows))
        if arm == "oversample":
            extra.append(rows.iloc[rng.integers(0, len(rows), n)].assign(is_aug=True))
        else:
            extra.append(synthesize(rows, feature_cols, arm, n, seed))
    return pd.concat([train] + extra, ignore_index=True) if extra else train


def main():
    P = Pipeline(os.path.join(HERE, "data", "mimiciv_cohort.csv"), os.path.join(HERE, "data", "eicu_cohort.csv"),
                 os.path.join(HERE, "results"))
    P.step_data()
    P.target_marginals = __import__("src.fairness", fromlist=["target_marginals_from"]).target_marginals_from(P.eicu_all, P.train)
    feature_cols = DropMaskingDDxEstimator().feature_cols
    kT, kA, kTe = slice_key(P.train), slice_key(P.A), slice_key(P.test)
    P.train = P.train.assign(slice=kT.values, is_aug=False)
    P.B = P.B.assign(slice=slice_key(P.B).values, is_aug=False)

    rows, c3 = [], []
    for seed in SEEDS:
        base = fit_estimator(P.train, P.target_marginals, seed)
        confB = certify(base, P.B)
        _, perA = evaluate(base, confB, P.A, kA)
        first_targets = worst_slices(perA)
        res, _ = evaluate(base, confB, P.test, kTe, first_targets)
        rows.append({"arm": "none", "round": 0, "seed": seed, "targets": "|".join(first_targets), **res})
        for arm in ["oversample", "tvae", "ctgan"]:
            train_r, targets, est = P.train, first_targets, base
            cumulative = []
            for r in range(1, N_ROUNDS + 1):
                cumulative = list(dict.fromkeys(cumulative + targets))
                train_r = augment(train_r, targets, arm, feature_cols, seed + 100 * r)
                est = fit_estimator(train_r, P.target_marginals, seed)
                conf = certify(est, P.B)                                   # REAL calibration, always
                res, _ = evaluate(est, conf, P.test, kTe, first_targets)  # referee on the pre-registered targets
                res_cum, _ = evaluate(est, conf, P.test, kTe, cumulative)
                rows.append({"arm": arm, "round": r, "seed": seed, "targets": "|".join(cumulative), **res,
                             "cumulative_target_coverage": res_cum.get("target_coverage"),
                             "cumulative_target_set_size": res_cum.get("target_set_size"),
                             "n_train": len(train_r)})
                _, perA = evaluate(est, conf, P.A, kA)                     # learning loop: re-target
                targets = worst_slices(perA)
                print(f"seed {seed} {arm:10s} round {r}: target cov {res['target_coverage']:.3f} size {res['target_set_size']:.2f}", flush=True)
        # C3 — calibrate on SYNTHETIC patients generated to mimic split B; judge on real test
        for kind in ["tvae", "ctgan"]:
            synB = synthesize(P.B, feature_cols, kind, len(P.B), seed)
            confS = certify(base, synB)
            res, _ = evaluate(base, confS, P.test, kTe)
            k = int(round(res["coverage"] * len(P.test))); lo, hi = clopper_pearson(k, len(P.test))
            c3.append({"generator": kind, "seed": seed, "real_coverage": res["coverage"], "ci_lo": lo, "ci_hi": hi,
                       "mean_set_size": res["mean_set_size"]})
            print(f"seed {seed} C3 {kind}: real coverage when calibrated on synthetic = {res['coverage']:.3f}", flush=True)

    out = os.path.join(HERE, "results")
    pd.DataFrame(rows).to_csv(os.path.join(out, "synthesis_loop.csv"), index=False)
    pd.DataFrame(c3).to_csv(os.path.join(out, "synthesis_calibrate_on_synthetic.csv"), index=False)
    print("done")


if __name__ == "__main__":
    main()
