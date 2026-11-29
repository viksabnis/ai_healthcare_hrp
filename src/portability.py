"""
Exploratory follow-up to experiment B (not pre-registered): why does the guarantee travel badly, and can it be fixed?

  1. Label harmonization: eICU labels come from APACHE admission categories, MIMIC labels from the primary discharge
     ICD code. Relabel eICU from its own primary ICD diagnosis with the SAME code groups as MIMIC
     (sql/extract_eicu_icd_labels.sql) and re-measure coverage on the same patients.
  2. Portability-aware inputs, chosen WITHOUT eICU labels (only eICU covariate availability):
       - hide site-specific inputs at random during training (same trick as bundle hiding), or
       - keep only inputs recorded similarly at both sites.

Every variant: same training patients, population weights, seed, full-bundle certificate calibrated on MIMIC split B,
judged on MIMIC test and on fully observed eICU stays. Requires DDX_FEATURES=rich (so all columns are loaded).
Aggregates only.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd

from .ddx_estimator import (DropMaskingDDxEstimator, BUNDLE_COLS, BUNDLE_EXTRA, FEATURE_SET, FREE_EXTRA,
                            UNIT_EXTRA, ADMIT_SOURCES)
from .conformal_aci import AdaptiveConformalDDx
from .fairness import compute_population_weights, target_marginals_from
from .stats import clopper_pearson

FULL = frozenset({1, 2, 3, 4})
BASE7 = ["age", "gender_num", "heart_rate", "sbp", "resp_rate", "spo2", "temp_f"]
GAP = 0.25   # availability gap (share of stays with a value, MIMIC train vs eICU) above which an input is site-specific


def cov_row(P, y, conf, prefix):
    sets = (1 - P) <= conf.get_threshold()
    sets[np.arange(len(P)), P.argmax(1)] = True              # never-empty, as in the main certificate
    cov = sets[np.arange(len(y)), y]
    lo, hi = clopper_pearson(int(cov.sum()), len(cov))
    return {f"{prefix}_n": len(y), f"{prefix}_coverage": cov.mean(), f"{prefix}_ci_lo": lo, f"{prefix}_ci_hi": hi,
            f"{prefix}_set_size": sets.sum(1).mean(), f"{prefix}_top1": (P.argmax(1) == y).mean()}, cov


def main():
    warnings.filterwarnings("ignore")
    assert FEATURE_SET == "rich", "run with DDX_FEATURES=rich"
    from .pipeline import Pipeline
    HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(HERE, "results", "portability"); os.makedirs(out, exist_ok=True)
    P = Pipeline(os.path.join(HERE, "data", "mimiciv_cohort.csv"), os.path.join(HERE, "data", "eicu_cohort.csv"), out)
    P.step_data()
    w = compute_population_weights(P.train, target_marginals_from(P.eicu_all, P.train))

    # ---------------- label harmonization table (eICU fully observed)
    icd = pd.read_csv(os.path.join(HERE, "data", "eicu_icd_labels.csv")).drop_duplicates("stay_id")
    E = P.eicu.merge(icd, on="stay_id", how="left")
    assert len(E) == len(P.eicu)
    has_icd = E.syndrome_label_icd.notna().to_numpy()
    agree = (E.syndrome_label[has_icd] == E.syndrome_label_icd[has_icd]).mean()
    xtab = pd.crosstab(E.syndrome_label[has_icd], E.syndrome_label_icd[has_icd])
    xtab.astype(object).where(xtab >= 11, "<11").to_csv(os.path.join(out, "eicu_apache_vs_icd_labels.csv"))   # small-cell suppression
    icd_cnt = E.syndrome_label_icd[has_icd].value_counts()
    icd_share = (icd_cnt / icd_cnt.sum()).round(2).astype(object).where(icd_cnt >= 11, "<11")
    mix = pd.DataFrame({"MIMIC_test": P.test.syndrome_label.value_counts(normalize=True).round(3),
                        "eICU_APACHE": E.syndrome_label.value_counts(normalize=True).round(3),
                        "eICU_ICD": icd_share})
    mix.to_csv(os.path.join(out, "label_mix_apache_vs_icd.csv"))

    # ---------------- input sets
    all_cols = DropMaskingDDxEstimator().feature_cols
    base_cols = BASE7 + [c for b in BUNDLE_COLS for c in BUNDLE_COLS[b] if c not in BUNDLE_EXTRA[b]]
    extra = [c for c in all_cols if c not in base_cols]
    avail_m, avail_e = P.train[extra].notna().mean(), P.eicu_all[extra].notna().mean()
    site_struct = UNIT_EXTRA + [f"admit_{a}" for a in ADMIT_SOURCES]
    unavailable = [c for c in extra if avail_e[c] == 0]
    gap = [c for c in extra if abs(avail_m[c] - avail_e[c]) > GAP and c not in unavailable]
    site_specific = sorted(set(site_struct) | set(unavailable) | set(gap), key=all_cols.index)
    portable = [c for c in all_cols if c not in site_specific]
    groups = {}
    for c in site_specific:   # hide related inputs together (e.g. all three GCS components)
        key = "icu" if c.startswith("icu_") else "admit" if c.startswith("admit_") else c.split("_")[0] if c.startswith(("gcs", "temp")) else c
        groups.setdefault(key, []).append(c)
    rule = {"gap_threshold": GAP, "site_structure": site_struct, "unavailable_at_eicu": unavailable,
            "availability_gap": {c: [round(float(avail_m[c]), 3), round(float(avail_e[c]), 3)] for c in gap},
            "hidden_groups": list(groups.values())}
    json.dump(rule, open(os.path.join(out, "portability_rule.json"), "w"), indent=1)

    variants = {
        "Base (pre-registered inputs)": dict(feature_cols=base_cols),
        "Richer, with ICU type": dict(feature_cols=all_cols),
        "Richer, no ICU type": dict(feature_cols=[c for c in all_cols if c not in UNIT_EXTRA]),
        "Richer, site-specific inputs hidden in training": dict(feature_cols=all_cols, extra_drop_groups=list(groups.values())),
        "Portable inputs only": dict(feature_cols=portable),
        "Portable inputs + hiding": dict(feature_cols=portable,
                                         extra_drop_groups=[[c] for c in portable if c in extra]),
    }
    rows = []
    for name, kw in variants.items():
        est = DropMaskingDDxEstimator(n_augmentations=4, random_state=P.seed, **kw).fit(P.train, sample_weight=w)
        enc = est.label_encoder
        conf = AdaptiveConformalDDx(alpha=0.10).calibrate(est.predict_proba_subset(P.B, FULL), enc.transform(P.B.syndrome_label))
        r = {"variant": name, "n_inputs": len(est.feature_cols)}
        PT = est.predict_proba_subset(P.test, FULL)
        r.update(cov_row(PT, enc.transform(P.test.syndrome_label), conf, "mimic")[0])
        PE = est.predict_proba_subset(E, FULL)
        ya = enc.transform(E.syndrome_label)
        ra, cova = cov_row(PE, ya, conf, "eicu_apache"); r.update(ra)
        for g in ["White", "Black"]:
            m = (E.race3 == g).to_numpy()
            r[f"eicu_apache_{g}"] = cova[m].mean()
        yi = enc.transform(E.syndrome_label_icd[has_icd])
        r.update(cov_row(PE[has_icd], yi, conf, "eicu_icd")[0])
        r.update({"eicu_apache_same_subset_coverage": cov_row(PE[has_icd], ya[has_icd], conf, "x")[0]["x_coverage"]})
        _, covi = cov_row(PE[has_icd], yi, conf, "y")
        for g in ["White", "Black"]:
            m = (E.race3[has_icd] == g).to_numpy()
            r[f"eicu_icd_{g}"] = covi[m].mean(); r[f"eicu_icd_{g}_n"] = int(m.sum())
        rows.append(r); print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if "coverage" in k or "set_size" in k}, flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out, "portability.csv"), index=False)
    summ = {"icd_label_available_share": float(has_icd.mean()), "n_icd": int(has_icd.sum()),
            "apache_icd_agreement": float(agree), "rule": rule}
    json.dump(summ, open(os.path.join(out, "summary_portability.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 250)
    print(tab.round(3).T.to_string()); print(mix.to_string()); print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
