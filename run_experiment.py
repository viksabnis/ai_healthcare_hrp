"""
CLI for the full analysis. All logic lives in src/pipeline.py (shared with the walkthrough notebook).

  python run_experiment.py                       # data/mimiciv_cohort.csv + data/eicu_cohort.csv -> results/
"""
import argparse
import os
import warnings

import pandas as pd

from src.pipeline import Pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
F3 = lambda x: f"{x:.3f}"


def show(title, df):
    print(f"\n=== {title} ===")
    print(df.to_string(float_format=F3) if isinstance(df, pd.DataFrame) else df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=os.path.join(HERE, "data", "mimiciv_cohort.csv"))
    ap.add_argument("--new_site_path", default=os.path.join(HERE, "data", "eicu_cohort.csv"))
    ap.add_argument("--results_dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    P = Pipeline(a.data_path, a.new_site_path, a.results_dir, n_bandit_seeds=a.seeds)
    o = P.run_all()

    show("Splits", o["data"]["splits"])
    show("Selection bias: label mix (fully-observed vs all)", o["data"]["label_mix"])
    show("Bundle availability", o["data"]["bundle_availability"])
    print("range-filtered values (MIMIC):", {k: v for k, v in o["data"]["range_filtered_mimic"].items() if v})
    print("range-filtered values (eICU): ", {k: v for k, v in o["data"]["range_filtered_eicu"].items() if v})
    show("Accuracy / coverage by workup stage (test, random-state certificate)", o["fit"]["accuracy_by_stage"])
    print("population weights (raked to eICU marginals):", tuple(round(x, 2) for x in o["fit"]["weights_range"]))
    show(f"Model selection on split B  (λ*={o['select']['lambda_star']}, k*={o['select']['k_star']})", o["select"]["selection_on_B"])
    show("Policy comparison on test (fixed-α coverage under three certificates)", o["policies"]["policy_table"])
    show("LinUCB seed variability (test)", o["policies"]["bandit_seeds"])
    show("Paired bootstrap: LinUCB minus comparator (95% CI)", o["bootstrap"]["bootstrap"])
    show("Disentangling temporal vs policy-state shift (random-state certificate unless noted)", o["disentangle"]["disentangle"])
    for k, v in o["fairness"]["audits"].items():
        show(f"Subgroup audit — LinUCB, policy-consistent certificate — by {k}", v)
    show("Per-race: marginal vs Mondrian vs weighted→eICU", o["fairness"]["per_race"])
    show("Multi-group online ACI (final α is the informative quantity)", o["fairness"]["multigroup_aci"])
    t = o["transfer"]
    show("Shift scores (classifier two-sample AUC)", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t["shift"].items() if k != "per_feature"})
    show("Most-shifted features", t["shift"]["per_feature"].head(8))
    show("Full-bundle certificate: MIMIC test vs eICU (coverage, set size)", t["mimic_vs_eicu_full_bundle"])
    show(f"Label shift: raw vs EM vs oracle (EM classes at bound: {t['em_classes_at_bound']})", t["posteriors"])
    show("Priors", t["priors"])
    show("eICU per-group coverage, source certificate, no recertification", t["no_recert"])
    show(f"Monitors (change point at t={o['monitors']['change_point']})", o["monitors"]["monitors"])
    show(f"Label budget — worst reportable group (n_eval ≥ 30), groups={o['label_budget']['groups']}", o["label_budget"]["summary"])
    show(f"Equity stop rule at eICU (k_g per ε: {o['equity']['k_g']})", o["equity"]["equity"])
    x = o["xai"]
    show("XAI-A: bundle Shapley — mean narrowing of the differential (set-size units) and per $100", x["bundle_summary"])
    print(f"efficiency (sum of phi = total change) max abs error: {x['efficiency_error']:.2e}")
    show("XAI criterion 1 — faithful to data: mean over k=1..3 of insertion curves (labels unseen by attribution)", x["insertion_auc"])
    show("XAI criterion 2 — faithful to algorithm: label-permuted model", x["randomisation"])
    show(f"XAI criterion 3 — useful: Shapley-per-dollar policy on test (k* on B = {x['shapley_policy_selected_k']})", x["shapley_policy_test"])
    show("XAI criterion 3 — actionability", x["actionability"])
    print("group rankings (training split):", x["rankings"])
    ss = x["site_shift"]
    show(f"XAI-C: site-shift Shapley — gap {ss['total_gap']:+.3f} = covariates {ss['explained_by_covariates']:+.3f} + residual {ss['residual']:+.3f}"
         f"  (efficiency err {ss['efficiency_error']:.1e}, max weight {ss['max_weight']:.1f})", ss["table"])
    show("A — periodic recertification over time (full-bundle predictor)", o["temporal"]["temporal"])
    show(f"D — IPW beyond fully-observed  {o['ipw']['diag']}", o["ipw"]["ipw_policy"])
    show("D — label mix: all stays vs fully-observed (unweighted / IPW)", o["ipw"]["ipw_label_mix"])
    show("M — low-resource test menus (recalibrated per menu)", o["menus"]["menus"])
    pl = o["menus"]["menus_by_label"]
    show("M3 — set-size increase vs full menu, by true syndrome", pl[pl.menu == "No Cardiac/Hepatic (no troponin)"][["true_syndrome", "n", "mean_set_size", "size_increase_vs_full"]])
    print(f"\nAll tables written to {a.results_dir}/")


if __name__ == "__main__":
    main()
