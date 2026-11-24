"""Experiment B summary: compare key results across feature sets (results/, results/rich_nounit/, results/rich/).
Reads only the aggregate tables written by run_experiment.py; writes results/feature_set_comparison.csv."""
import json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {"base (pre-registered)": "results", "+ bedside, history, wider panels": "results/rich_nounit",
        "+ ICU type": "results/rich"}


def rd(d, name, **kw):
    return pd.read_csv(os.path.join(ROOT, d, f"{name}.csv"), **kw)


rows = {}
for label, d in SETS.items():
    pol = rd(d, "policy_table", index_col=0)
    lin = [i for i in pol.index if i.startswith("LinUCB")][0]
    dis = rd(d, "disentangle_coverage", index_col=0)
    rnd_later = dis[dis.case == "later years, random states"].coverage.iloc[0]
    tr = rd(d, "transfer_no_recert_by_race3", index_col=0)
    race = rd(d, "audit_race_grp", index_col=0)
    site = rd(d, "xai_site_shift_shapley", index_col=0)
    temp = rd(d, "temporal_recertification", index_col=0)
    st = temp[(temp.strategy == "Static") & (temp.period == "2017 - 2019")].coverage.iloc[0]
    aci = temp[(temp.strategy == "Online ACI") & (temp.period == "2017 - 2019")].mean_set_size.iloc[0]
    rows[label] = {
        "top1_all_tests": pol.loc["All bundles", "top1"], "top3_all_tests": pol.loc["All bundles", "top3"],
        "list_len_all_tests": pol.loc["All bundles", "set_size_policy_cert"],
        "top1_vitals_only": pol.loc["No labs", "top1"],
        "coverage_later_years_random_states": rnd_later,
        "linucb_cost": pol.loc[lin, "mean_cost"], "linucb_top1": pol.loc[lin, "top1"],
        "eicu_coverage_full_bundle": rd(d, "transfer_posteriors", index_col=0).loc["raw", "coverage_src_cert"],
        "eicu_white": tr.loc["White", "coverage"] if "White" in tr.index else None,
        "eicu_black": tr.loc["Black", "coverage"] if "Black" in tr.index else None,
        "mimic_black_agent": race.loc["Black", "coverage"],
        "static_2017_19": st, "aci_list_2017_19": aci,
    }
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, "results", "feature_set_comparison.csv"))
print(out.round(3).to_string())
