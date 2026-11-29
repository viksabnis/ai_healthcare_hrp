"""
End-to-end analysis pipeline. Each step is a method that returns tidy outputs and stores them on the
object, so run_experiment.py and the walkthrough notebook execute exactly the same code.

Splits (chronological on anchor_year_group, then):
  train  : first 50 % of ALL stays            -> drop-masking estimator (partially observed is fine)
  A      : half of the fully-observed stays in the 50–75 % window -> random-state conformal + bandit training
  B      : the other half                      -> model selection (lambda, k) + policy-consistent calibration
  test   : fully-observed stays in the last 25 % (later years)     -> all reported numbers
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .ddx_estimator import DropMaskingDDxEstimator, BUNDLE_COLS
from .conformal_aci import AdaptiveConformalDDx
from .bandit_stewardship import (BUNDLE_COSTS, BUNDLE_NAMES, SubsetProbCache, train_bandit, rollout, set_metrics,
                                 policy_none, policy_all, policy_fixed, policy_random,
                                 policy_cheapest_first, policy_bandit)
from .fairness import (add_group_columns, compute_population_weights, target_marginals_from,
                       MondrianConformalDDx, MultiGroupACI, EquityStopRule)
from .stats import clopper_pearson, coverage_by_group, paired_bootstrap, StageConformalDDx, MIN_N
from .transfer import (shift_scores, prior_adaptation_em, reweight_priors, run_monitors,
                       label_budget_curve, summarise_budget_curve)

ALPHA = 0.10
REP_COLS = {1: "b1_wbc", 2: "b2_lactate", 3: "b3_troponin_t", 4: "b4_bicarbonate"}
PHYSIO_RANGES = {
    "age": (18, 100), "heart_rate": (20, 250), "sbp": (40, 300), "resp_rate": (4, 70), "spo2": (50, 100),
    "temp_f": (85, 110), "b1_wbc": (0, 200), "b1_hemoglobin": (2, 25), "b1_platelets": (1, 2000),
    "b1_sodium": (100, 180), "b1_potassium": (1.5, 10), "b1_creatinine": (0.1, 30), "b1_bun": (1, 300),
    "b2_lactate": (0.1, 30), "b2_ph_abg": (6.5, 8.0), "b2_pco2": (5, 200), "b3_troponin_t": (0, 100),
    "b3_bilirubin": (0, 80), "b3_ast": (1, 40000), "b3_inr": (0.5, 25), "b4_albumin": (0.5, 7),
    "b4_lipase": (1, 20000), "b4_bicarbonate": (2, 60),
    # experiment B extras (only present under DDX_FEATURES=rich*)
    "hr_min": (20, 250), "hr_max": (20, 250), "sbp_min": (40, 300), "sbp_max": (40, 300), "map_min": (20, 200),
    "rr_max": (4, 70), "spo2_min": (50, 100), "temp_min": (85, 110), "temp_max": (85, 110), "urine_6h": (0, 5000),
    "b1_glucose": (10, 2000), "b1_chloride": (50, 150), "b1_anion_gap": (0, 60), "b1_hematocrit": (5, 75),
    "b2_po2": (10, 700), "b2_base_excess": (-40, 40), "b3_ddimer": (0, 100000), "b3_ntprobnp": (0, 100000),
    "b3_ckmb": (0, 1000), "b4_alt": (1, 20000), "b4_alp": (1, 5000), "b4_calcium": (2, 20), "b4_magnesium": (0.2, 10),
    "b4_phosphate": (0.2, 20),
}


def merge_extra_features(df: pd.DataFrame, cohort_path: str) -> pd.DataFrame:
    """Experiment B: left-join <cohort>_extra_features.csv on stay_id and one-hot the categorical context columns.
    Rows, labels and splits are unchanged (the join never adds or drops stays)."""
    from .ddx_estimator import FEATURE_SET, ICU_TYPES, ADMIT_SOURCES
    if not FEATURE_SET.startswith("rich"):
        return df
    extra = pd.read_csv(cohort_path.replace("_cohort.csv", "_extra_features.csv"))
    extra = extra.drop_duplicates("stay_id")
    for u in ICU_TYPES:
        extra[f"icu_{u}"] = (extra["icu_type"] == u).astype(float)
    for a in ADMIT_SOURCES:
        extra[f"admit_{a}"] = (extra["admit_source"] == a).astype(float)
    n = len(df)
    df = df.merge(extra.drop(columns=["icu_type", "admit_source"]), on="stay_id", how="left")
    assert len(df) == n
    return df


def clean_cohort(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Gender parsing (M/Male), temperature unit repair, physiologic range filtering, fully-observed recomputed."""
    df = df.copy()
    g = df["gender"].astype(str).str.strip().str.upper().str[0]
    df["gender_num"] = np.where(g == "M", 1.0, np.where(g == "F", 0.0, np.nan))
    if "temp_f" in df:
        c = df["temp_f"].between(30, 45)                      # Celsius recorded in a Fahrenheit column
        df.loc[c, "temp_f"] = df.loc[c, "temp_f"] * 9 / 5 + 32
    report = {}
    for col, (lo, hi) in PHYSIO_RANGES.items():
        if col in df:
            bad = df[col].notna() & ~df[col].between(lo, hi)
            report[col] = int(bad.sum())
            df.loc[bad, col] = np.nan
    df["is_fully_observed"] = df[list(REP_COLS.values())].notna().all(axis=1).astype(int)
    return add_group_columns(df), report


class Pipeline:
    def __init__(self, mimic_path: str, eicu_path: str, results_dir: str, seed: int = 0, n_bandit_seeds: int = 5):
        self.mimic_path, self.eicu_path, self.results_dir = mimic_path, eicu_path, results_dir
        self.seed, self.n_bandit_seeds = seed, n_bandit_seeds
        os.makedirs(results_dir, exist_ok=True)
        self.summary: dict = {}

    def _save(self, name, df):
        df.to_csv(os.path.join(self.results_dir, f"{name}.csv"))
        return df

    # ------------------------------------------------------------------ 1. data
    def step_data(self):
        raw_m = merge_extra_features(pd.read_csv(self.mimic_path), self.mimic_path)
        raw_e = merge_extra_features(pd.read_csv(self.eicu_path), self.eicu_path)
        self.mimic, rep_m = clean_cohort(raw_m)
        self.eicu_all, rep_e = clean_cohort(raw_e)
        self.mimic = self.mimic.sort_values(["anchor_year_group", "stay_id"]).reset_index(drop=True)
        n = len(self.mimic)
        self.train = self.mimic.iloc[: n // 2].reset_index(drop=True)
        calp = self.mimic.iloc[n // 2: 3 * n // 4]
        calp = calp[calp["is_fully_observed"] == 1].sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        self.A, self.B = calp.iloc[: len(calp) // 2].reset_index(drop=True), calp.iloc[len(calp) // 2:].reset_index(drop=True)
        t = self.mimic.iloc[3 * n // 4:]
        self.test_all = t.reset_index(drop=True)
        self.test = t[t["is_fully_observed"] == 1].reset_index(drop=True)
        self.eicu = self.eicu_all[self.eicu_all["is_fully_observed"] == 1].reset_index(drop=True)

        def mix(d):
            return d["syndrome_label"].value_counts(normalize=True)
        sel = pd.DataFrame({"MIMIC_all": mix(self.mimic), "MIMIC_fully_obs": mix(self.mimic[self.mimic.is_fully_observed == 1]),
                            "MIMIC_test": mix(self.test), "eICU_all": mix(self.eicu_all), "eICU_fully_obs": mix(self.eicu)}).round(3)
        avail = pd.DataFrame({f"B{b} {c}": [self.mimic[c].notna().mean(), self.eicu_all[c].notna().mean()]
                              for b, c in REP_COLS.items()}, index=["MIMIC", "eICU"]).T.round(3)
        splits = pd.DataFrame([
            {"split": "train (all)", "n": len(self.train), "years": f"{self.train.anchor_year_group.min()} → {self.train.anchor_year_group.max()}"},
            {"split": "A (fully obs.)", "n": len(self.A), "years": f"{self.A.anchor_year_group.min()} → {self.A.anchor_year_group.max()}"},
            {"split": "B (fully obs.)", "n": len(self.B), "years": f"{self.B.anchor_year_group.min()} → {self.B.anchor_year_group.max()}"},
            {"split": "test (fully obs.)", "n": len(self.test), "years": f"{self.test.anchor_year_group.min()} → {self.test.anchor_year_group.max()}"},
            {"split": "eICU (fully obs.)", "n": len(self.eicu), "years": f"{self.eicu.anchor_year_group.min()} → {self.eicu.anchor_year_group.max()}"},
        ]).set_index("split")
        self.summary.update({"n_mimic": n, "n_mimic_fully_obs": int(self.mimic.is_fully_observed.sum()),
                             "n_eicu": len(self.eicu_all), "n_eicu_fully_obs": len(self.eicu),
                             "eicu_hospitals_fully_obs": int(self.eicu.hospital_id.nunique()),
                             "eicu_top2_hospital_share": float(self.eicu.hospital_id.value_counts(normalize=True).head(2).sum())})
        self._save("label_mix_selection_bias", sel); self._save("bundle_availability", avail); self._save("splits", splits)
        return {"splits": splits, "label_mix": sel, "bundle_availability": avail,
                "range_filtered_mimic": rep_m, "range_filtered_eicu": rep_e}

    # ------------------------------------------------------------------ 2. estimator + caches + certificates
    def step_fit(self):
        self.target_marginals = target_marginals_from(self.eicu_all, self.train)
        self.w_train = compute_population_weights(self.train, self.target_marginals)
        self.est = DropMaskingDDxEstimator(n_augmentations=4, random_state=self.seed).fit(self.train, sample_weight=self.w_train)
        enc = self.est.label_encoder
        self.classes = list(enc.classes_); self.K = len(self.classes)
        self.other_idx = self.classes.index("Other") if "Other" in self.classes else None
        self.yA, self.yB, self.yT = (enc.transform(d["syndrome_label"]) for d in (self.A, self.B, self.test))
        self.yE = enc.transform(self.eicu["syndrome_label"])
        self.cA, self.cB, self.cT, self.cE = (SubsetProbCache(self.est, d) for d in (self.A, self.B, self.test, self.eicu))

        rng = np.random.default_rng(self.seed)
        self.rsA = [frozenset(b for b in [1, 2, 3, 4] if rng.random() < 0.5) for _ in range(len(self.A))]
        PA = np.vstack([self.cA.probs[s][i] for i, s in enumerate(self.rsA)])
        nbA = np.array([len(s) for s in self.rsA])
        self.conf_rs = AdaptiveConformalDDx(alpha=ALPHA).calibrate(PA, self.yA)              # random-state certificate
        self.conf_stage = StageConformalDDx(alpha=ALPHA).calibrate(PA, self.yA, nbA)         # stage-Mondrian
        self.conf_full = AdaptiveConformalDDx(alpha=ALPHA).calibrate(self.cB.probs[frozenset({1, 2, 3, 4})], self.yB)  # full-bundle certificate (for transfer)

        stages = {k: frozenset(range(1, k + 1)) for k in range(5)}
        acc = pd.DataFrame({f"{k} bundles (1..{k})" if k else "vitals only":
                            {"top1": float((self.cT.probs[s].argmax(1) == self.yT).mean()),
                             "coverage_rs_cert": set_metrics(self.cT.probs[s], self.yT, self.conf_rs)["coverage"],
                             "mean_set_size": set_metrics(self.cT.probs[s], self.yT, self.conf_rs)["mean_set_size"]}
                            for k, s in stages.items()}).T
        self.summary["weights_max"] = float(self.w_train.max())
        return {"accuracy_by_stage": self._save("accuracy_by_stage", acc), "target_marginals": self.target_marginals,
                "weights_range": (float(self.w_train.min()), float(self.w_train.max())),
                "tau_rs": self.conf_rs.get_threshold(), "tau_stage": self.conf_stage.tau}

    # ------------------------------------------------------------------ 3. model selection on B
    def step_select(self, lambdas=(0.0005, 0.001, 0.002, 0.003, 0.006, 0.012), ks=(1, 2, 3, 4, 5)):
        allB = rollout(self.cB, policy_all()); mAll = set_metrics(allB["probs"], self.yB, self.conf_rs)
        target_top3 = mAll["top3_hit"].mean() - 0.01
        rows, self.bandits_by_lambda = [], {}
        for lam in lambdas:
            b, rew = train_bandit(self.cA, self.yA, self.conf_rs, self.K, lambda_cost=lam, seed=self.seed)
            self.bandits_by_lambda[lam] = (b, rew)
            r = rollout(self.cB, policy_bandit(b)); m = set_metrics(r["probs"], self.yB, self.conf_rs)
            rows.append({"policy": "LinUCB", "param": lam, "top1": m["top1_hit"].mean(), "top3": m["top3_hit"].mean(), "cost": r["cost"].mean()})
        for k in ks:
            r = rollout(self.cB, policy_cheapest_first(self.conf_rs, k)); m = set_metrics(r["probs"], self.yB, self.conf_rs)
            rows.append({"policy": "Cheapest-first", "param": k, "top1": m["top1_hit"].mean(), "top3": m["top3_hit"].mean(), "cost": r["cost"].mean()})
        sel = pd.DataFrame(rows)

        def pick(name):
            d = sel[sel.policy == name]
            ok = d[d.top3 >= target_top3]
            return (ok.sort_values("cost").iloc[0] if len(ok) else d.sort_values("top3", ascending=False).iloc[0])["param"]
        self.lam_star, self.k_star = float(pick("LinUCB")), int(pick("Cheapest-first"))
        self.summary.update({"lambda_star": self.lam_star, "k_star": self.k_star, "selection_rule": "cheapest with top3 >= All-bundles top3 - 0.01 on split B"})
        return {"selection_on_B": self._save("selection_on_B", sel), "lambda_star": self.lam_star, "k_star": self.k_star,
                "target_top3_on_B": target_top3}

    # ------------------------------------------------------------------ 4. policy comparison on test
    def _policies(self, bandit):
        return {
            "No labs": policy_none(),
            "Random bundle": policy_random(np.random.default_rng(self.seed)),
            "Chem/Heme only": policy_fixed([1]),
            "Chem/Heme → Gas/Lactate": policy_fixed([1, 2]),
            f"Cheapest-first (k={self.k_star})": policy_cheapest_first(self.conf_rs, self.k_star),
            f"LinUCB (λ={self.lam_star})": policy_bandit(bandit),
            "All bundles": policy_all(),
        }

    def step_policies(self):
        self.bandits = [train_bandit(self.cA, self.yA, self.conf_rs, self.K, self.lam_star, seed=s) for s in range(self.n_bandit_seeds)]
        self.roll_T, self.roll_B, self.conf_pc, rows = {}, {}, {}, []
        for name, pol in self._policies(self.bandits[0][0]).items():
            rT, rB = rollout(self.cT, pol), rollout(self.cB, pol)
            # policy-consistent certificate: calibrate on THIS policy's end states on split B
            cpc = AdaptiveConformalDDx(alpha=ALPHA).calibrate(rB["probs"], self.yB)
            self.roll_T[name], self.roll_B[name], self.conf_pc[name] = rT, rB, cpc
            m_rs = set_metrics(rT["probs"], self.yT, self.conf_rs, self.other_idx)
            m_pc = set_metrics(rT["probs"], self.yT, cpc, self.other_idx)
            m_st = set_metrics(rT["probs"], self.yT, self.conf_stage, self.other_idx, n_bundles=rT["n_bundles"])
            aci = self.conf_rs.evaluate_online_aci(rT["probs"], self.yT)
            rows.append({"policy": name, "top1": m_pc["top1_hit"].mean(), "top3": m_pc["top3_hit"].mean(),
                         "mean_cost": rT["cost"].mean(), "bundles": rT["n_bundles"].mean(),
                         "cov_random_state_cert": m_rs["coverage"], "cov_stage_cert": m_st["coverage"],
                         "cov_policy_cert": m_pc["coverage"], "set_size_policy_cert": m_pc["mean_set_size"],
                         "p_singleton": m_pc["p_singleton"], "p_size_le3": m_pc["p_size_le3"],
                         "confident_error": m_pc["confident_error_rate"], "other_in_set": m_pc["other_in_set_rate"],
                         "aci_online_cov_by_construction": aci["empirical_coverage"]})
        tab = pd.DataFrame(rows).set_index("policy")
        # seed variability for the bandit
        seed_rows = []
        for s, (b, _) in enumerate(self.bandits):
            r = rollout(self.cT, policy_bandit(b)); m = set_metrics(r["probs"], self.yT, self.conf_rs)
            seed_rows.append({"seed": s, "top1": m["top1_hit"].mean(), "top3": m["top3_hit"].mean(), "cost": r["cost"].mean()})
        seeds = pd.DataFrame(seed_rows).set_index("seed")
        fr = []
        for lam, (b, _) in self.bandits_by_lambda.items():
            r = rollout(self.cT, policy_bandit(b)); m = set_metrics(r["probs"], self.yT, self.conf_rs)
            fr.append({"family": "LinUCB", "param": lam, "top1": m["top1_hit"].mean(), "top3": m["top3_hit"].mean(), "cost": r["cost"].mean()})
        for k in (1, 2, 3, 4, 5):
            r = rollout(self.cT, policy_cheapest_first(self.conf_rs, k)); m = set_metrics(r["probs"], self.yT, self.conf_rs)
            fr.append({"family": "Cheapest-first", "param": k, "top1": m["top1_hit"].mean(), "top3": m["top3_hit"].mean(), "cost": r["cost"].mean()})
        for s_, (b, _) in enumerate(self.bandits):
            r = rollout(self.cT, policy_bandit(b)); m = set_metrics(r["probs"], self.yT, self.conf_rs)
            fr.append({"family": f"LinUCB seeds (λ*)", "param": s_, "top1": m["top1_hit"].mean(), "top3": m["top3_hit"].mean(), "cost": r["cost"].mean()})
        for name in ["No labs", "Chem/Heme only", "Chem/Heme → Gas/Lactate", "All bundles"]:
            fr.append({"family": "fixed", "param": name, "top1": tab.loc[name, "top1"], "top3": tab.loc[name, "top3"], "cost": tab.loc[name, "mean_cost"]})
        self.frontier = self._save("frontier_test", pd.DataFrame(fr))
        self.summary["bandit_seed_sd"] = seeds.std().round(4).to_dict()
        return {"policy_table": self._save("policy_table", tab), "bandit_seeds": self._save("bandit_seeds", seeds), "frontier": self.frontier}

    # ------------------------------------------------------------------ 5. paired bootstrap
    def step_bootstrap(self, n_boot=2000):
        lin = f"LinUCB (λ={self.lam_star})"
        def per_patient(name):
            r = self.roll_T[name]; m = set_metrics(r["probs"], self.yT, self.conf_pc[name])
            return {"top1": m["top1_hit"], "top3": m["top3_hit"], "cost": r["cost"], "coverage_policy_cert": m["covered"],
                    "set_size": m["size"]}
        out = {}
        for other in ["All bundles", f"Cheapest-first (k={self.k_star})", "Chem/Heme → Gas/Lactate"]:
            out[other] = paired_bootstrap(per_patient(lin), per_patient(other), n_boot=n_boot, seed=self.seed)
        tab = pd.concat(out, names=["comparator"])
        return {"bootstrap": self._save("bootstrap_linucb_vs", tab)}

    # ------------------------------------------------------------------ 6. disentangle temporal vs policy-state shift
    def step_disentangle(self):
        rng = np.random.default_rng(self.seed + 1)
        def random_states(cache):
            return np.vstack([cache.probs[frozenset(b for b in [1, 2, 3, 4] if rng.random() < 0.5)][i] for i in range(cache.n)])
        PB_rs, PT_rs = random_states(self.cB), random_states(self.cT)
        rows = []
        def add(label, period, states, cert, probs, y, nb=None):
            m = set_metrics(probs, y, cert, n_bundles=nb)
            k, n = int(m["covered"].sum()), len(y); lo, hi = clopper_pearson(k, n)
            rows.append({"case": label, "period": period, "states": states, "coverage": k / n, "ci_lo": lo, "ci_hi": hi,
                         "mean_set_size": m["mean_set_size"], "n": n})
        add("in-period, random states", "B (2011–16)", "random", self.conf_rs, PB_rs, self.yB)
        add("later years, random states", "test", "random", self.conf_rs, PT_rs, self.yT)
        for name in [f"LinUCB (λ={self.lam_star})", f"Cheapest-first (k={self.k_star})", "All bundles"]:
            rB, rT = self.roll_B[name], self.roll_T[name]
            add(f"in-period, {name} end states", "B (2011–16)", name, self.conf_rs, rB["probs"], self.yB)
            add(f"later years, {name} end states", "test", name, self.conf_rs, rT["probs"], self.yT)
            add(f"  fix: stage-Mondrian cert", "test", name, self.conf_stage, rT["probs"], self.yT, rT["n_bundles"])
            add(f"  fix: policy-consistent cert", "test", name, self.conf_pc[name], rT["probs"], self.yT)
        tab = pd.DataFrame(rows)
        lin = tab[tab.states == f"LinUCB (λ={self.lam_star})"]
        self.summary["disentangle"] = {
            "random_state_in_period": float(tab.iloc[0].coverage), "random_state_test": float(tab.iloc[1].coverage),
            "linucb_end_state_in_period": float(lin.iloc[0].coverage), "linucb_end_state_test": float(lin.iloc[1].coverage),
            "linucb_policy_cert_test": float(lin.iloc[3].coverage)}
        return {"disentangle": self._save("disentangle_coverage", tab)}

    # ------------------------------------------------------------------ 7. fairness
    def step_fairness(self):
        name = f"LinUCB (λ={self.lam_star})"
        rT, rB = self.roll_T[name], self.roll_B[name]
        m_pc = set_metrics(rT["probs"], self.yT, self.conf_pc[name])
        audits = {key: coverage_by_group(self.test[key].to_numpy(), m_pc["covered"], m_pc["size"], rT["cost"],
                                         (m_pc["size"] == 1) & ~m_pc["covered"])
                  for key in ["sex", "age_band", "race_grp"]}
        # per-race: marginal (policy cert) vs Mondrian (per race, on B end states) vs weighted toward eICU marginals
        mond = MondrianConformalDDx(alpha=ALPHA, min_group_n=MIN_N).calibrate(rB["probs"], self.yB, self.B["race_grp"].to_numpy())
        wB = compute_population_weights(self.B, self.target_marginals)
        wtd = MondrianConformalDDx(alpha=ALPHA, min_group_n=10**9).calibrate(rB["probs"], self.yB, self.B["race_grp"].to_numpy(), weights=wB)
        rows = []
        for race in sorted(self.test["race_grp"].unique()):
            idx = np.where(self.test["race_grp"].to_numpy() == race)[0]
            for label, sets in [("marginal", [m_pc["sets"][i] for i in idx]),
                                ("mondrian", [mond.predict_set(rT["probs"][i], race) for i in idx]),
                                ("weighted→eICU", [wtd.predict_set(rT["probs"][i], "__global__") for i in idx])]:
                k = int(sum(int(self.yT[i]) in sets[j] for j, i in enumerate(idx))); lo, hi = clopper_pearson(k, len(idx))
                rows.append({"race": race, "calibration": label, "n": len(idx), "coverage": k / len(idx), "ci_lo": lo, "ci_hi": hi,
                             "mean_set_size": float(np.mean([len(s) for s in sets])),
                             "mondrian_fallback": label == "mondrian" and mond.group_n.get(race, 0) < MIN_N})
        per_race = pd.DataFrame(rows)
        base = 1.0 - rB["probs"][np.arange(len(self.yB)), self.yB]
        mg = MultiGroupACI(base, alpha=ALPHA).run(rT["probs"], self.yT, self.test["race_grp"].to_numpy())
        mg_tab = mg.groupby("group").agg(n=("covered", "size"), final_alpha=("alpha_t", "last"), mean_set_size=("set_size", "mean"),
                                         online_cov_by_construction=("covered", "mean"))
        for k, v in audits.items():
            self._save(f"audit_{k}", v)
        self._save("per_race_calibration", per_race); self._save("multigroup_aci", mg_tab)
        self.mg_trace = mg
        return {"audits": audits, "per_race": per_race, "multigroup_aci": mg_tab}

    # ------------------------------------------------------------------ 8. transfer
    def step_transfer(self):
        feats = self.est.feature_cols
        sh = shift_scores(self.test, self.eicu, feats, seed=self.seed)
        full = frozenset({1, 2, 3, 4})
        P_raw = self.cE.probs[full]
        trainpri = np.bincount(self.est.label_encoder.transform(self.train["syndrome_label"]), minlength=self.K) / len(self.train)
        truepri = np.bincount(self.yE, minlength=self.K) / len(self.yE)
        em_pri, P_em, n_bound = prior_adaptation_em(P_raw, trainpri)
        P_or = reweight_priors(P_raw, trainpri, truepri)
        self.P_eicu = P_raw
        rows = []
        for label, P in [("raw", P_raw), ("EM-adjusted (0 labels)", P_em), ("oracle priors (ceiling)", P_or)]:
            m = set_metrics(P, self.yE, self.conf_full, self.other_idx)
            rows.append({"posteriors": label, "top1": m["top1_hit"].mean(), "top3": m["top3_hit"].mean(),
                         "coverage_src_cert": m["coverage"], "mean_set_size": m["mean_set_size"],
                         "confident_error": m["confident_error_rate"]})
        prior_tab = pd.DataFrame({"train_prior": trainpri, "em_estimate": em_pri, "true_eicu": truepri}, index=self.classes)
        m_raw = set_metrics(P_raw, self.yE, self.conf_full)
        no_recert = coverage_by_group(self.eicu["race3"].to_numpy(), m_raw["covered"], m_raw["size"], None,
                                      (m_raw["size"] == 1) & ~m_raw["covered"])
        mimic_full = set_metrics(self.cT.probs[full], self.yT, self.conf_full)
        self.summary["transfer"] = {"shift_auc": {k: v for k, v in sh.items() if k not in ("per_feature", "complete_features_used")},
                                    "em_classes_at_bound": n_bound,
                                    "mimic_test_full_cov": mimic_full["coverage"], "mimic_test_full_size": mimic_full["mean_set_size"],
                                    "eicu_raw_cov": m_raw["coverage"], "eicu_raw_size": m_raw["mean_set_size"]}
        self._save("shift_per_feature", sh["per_feature"]); self._save("transfer_posteriors", pd.DataFrame(rows).set_index("posteriors"))
        self._save("transfer_priors", prior_tab); self._save("transfer_no_recert_by_race3", no_recert)
        return {"shift": sh, "posteriors": pd.DataFrame(rows).set_index("posteriors"), "priors": prior_tab,
                "no_recert": no_recert, "em_classes_at_bound": n_bound,
                "mimic_vs_eicu_full_bundle": {"MIMIC test": (mimic_full["coverage"], mimic_full["mean_set_size"]),
                                              "eICU": (m_raw["coverage"], m_raw["mean_set_size"])}}

    # ------------------------------------------------------------------ 9. monitors
    def step_monitors(self, n_in: int = 500):
        full = frozenset({1, 2, 3, 4})
        rng = np.random.default_rng(self.seed)
        PT = self.cT.probs[full]; idx_in = rng.permutation(len(PT))[:n_in]
        stream = np.vstack([PT[idx_in], self.P_eicu]); y_stream = np.r_[self.yT[idx_in], self.yE]
        tab, stats = run_monitors(self.cB.probs[full], stream, n_in, self.conf_full, self.other_idx)
        sets = [self.conf_full.predict_set(p) for p in stream]
        stats["covered"] = [int(y_stream[i]) in sets[i] for i in range(len(y_stream))]
        stats["t"] = np.arange(len(stats)); self.monitor_stream, self.monitor_change = stats, n_in
        return {"monitors": self._save("monitors", tab), "change_point": n_in}

    # ------------------------------------------------------------------ 10. label budget
    def step_label_budget(self, n_seeds=10):
        curve = label_budget_curve(self.P_eicu, self.yE, self.eicu["race3"].to_numpy(),
                                   budgets=(0, 25, 50, 100, 200, 300), n_seeds=n_seeds, eval_frac=0.5,
                                   source_conformal=self.conf_full, seed=self.seed)
        summ = summarise_budget_curve(curve)
        self._save("label_budget_curve_raw", curve); self._save("label_budget_summary", summ)
        self.budget_curve = curve
        return {"summary": summ, "groups": self.eicu["race3"].value_counts().to_dict()}

    # ------------------------------------------------------------------ 11. equity stop rule at the new site
    def step_equity(self, n_local=400, eps_grid=(0.05, 0.075, 0.10, 0.15), rule_min_n=20):
        rng = np.random.default_rng(self.seed + 2)
        n = len(self.eicu); cal = rng.choice(n, size=min(n_local, n * 2 // 5), replace=False); ev = np.setdiff1d(np.arange(n), cal)
        rs = [frozenset(b for b in [1, 2, 3, 4] if rng.random() < 0.5) for _ in cal]
        P_cal = np.vstack([self.cE.probs[s][i] for s, i in zip(rs, cal)])
        conf_local = AdaptiveConformalDDx(alpha=ALPHA).calibrate(P_cal, self.yE[cal])   # same probability source as evaluation
        stages = [self.cE.probs[frozenset(range(1, k + 1))][cal] for k in range(4)]
        g = self.eicu["race3"].to_numpy()

        # evaluation cache restricted to `ev`
        sub = SubsetProbCache.__new__(SubsetProbCache); sub.n = len(ev); sub.probs = {S: P[ev] for S, P in self.cE.probs.items()}
        base = policy_bandit(self.bandits[0][0])
        rows = []
        def run(label, pol, eps=None):
            r = rollout(sub, pol); m = set_metrics(r["probs"], self.yE[ev], conf_local)
            t = coverage_by_group(g[ev], m["covered"], m["size"], r["cost"], (m["size"] == 1) & ~m["covered"])
            for grp, row in t.iterrows():
                rows.append({"policy": label, "epsilon": eps, "group": grp, **row.to_dict()})
            rows.append({"policy": label, "epsilon": eps, "group": "ALL", "n": len(ev), "coverage": m["coverage"],
                         "mean_set_size": m["mean_set_size"], "mean_cost": r["cost"].mean(),
                         "confident_error_rate": m["confident_error_rate"]})
        run("LinUCB (unconstrained)", base)
        ks = {}
        for eps in eps_grid:
            rule = EquityStopRule(epsilon=eps, min_group_n=rule_min_n).calibrate(stages, self.yE[cal], g[cal], conf_local)
            ks[eps] = rule.k_g
            run("LinUCB + equity stop rule", rule.wrap(base, conf_local, g[ev]), eps)
        tab = pd.DataFrame(rows)
        self._save("equity_new_site", tab)
        return {"equity": tab, "k_g": ks}

    # ------------------------------------------------------------------ 12. explainability (bundle + site-shift Shapley)
    def step_xai(self, n_boot=500):
        from .xai import (bundle_shapley, summarise_bundle_shapley, insertion_curves, area_under_insertion,
                          randomisation_check, rankings_from_summary, policy_shapley_per_dollar, actionability,
                          site_shift_shapley)
        out = {}
        # A. exact bundle Shapley on set size, MIMIC test and eICU, same certificate
        phiT, infoT = bundle_shapley(self.cT, self.conf_rs, self.yT)
        phiE, infoE = bundle_shapley(self.cE, self.conf_rs, self.yE)
        summ = pd.concat([
            summarise_bundle_shapley(phiT, label="MIMIC test").assign(site="MIMIC test"),
            summarise_bundle_shapley(phiE, label="eICU").assign(site="eICU"),
            summarise_bundle_shapley(phiT, self.test["race3"]).assign(site="MIMIC test"),
            summarise_bundle_shapley(phiE, self.eicu["race3"]).assign(site="eICU"),
        ], ignore_index=True)
        out["bundle_summary"] = self._save("xai_bundle_shapley_summary", summ)
        out["efficiency_error"] = max(infoT["efficiency_max_abs_error"], infoE["efficiency_max_abs_error"])

        # criterion 1 — faithful to the data
        curves = insertion_curves(infoT["values"], infoT["phi"], len(self.yT))
        out["insertion_curves"] = self._save("xai_insertion_curves", curves)
        out["insertion_auc"] = self._save("xai_insertion_auc", area_under_insertion(curves))

        # criterion 2 — faithful to the algorithm: label-permuted model
        rng = np.random.default_rng(self.seed + 7)
        tr_perm = self.train.copy(); tr_perm["syndrome_label"] = rng.permutation(tr_perm["syndrome_label"].to_numpy())
        est_r = DropMaskingDDxEstimator(n_augmentations=4, random_state=self.seed).fit(tr_perm, sample_weight=self.w_train)
        cA_r, cT_r = SubsetProbCache(est_r, self.A), SubsetProbCache(est_r, self.test)
        PA_r = np.vstack([cA_r.probs[s][i] for i, s in enumerate(self.rsA)])
        yA_r = est_r.label_encoder.transform(self.A["syndrome_label"])
        conf_r = AdaptiveConformalDDx(alpha=ALPHA).calibrate(PA_r, yA_r)
        phiT_r, _ = bundle_shapley(cT_r, conf_r)
        out["randomisation"] = randomisation_check(phiT, phiT_r)

        # criterion 3 — useful to the user: prospective policy from TRAINING-split group averages
        phiA, _ = bundle_shapley(self.cA, self.conf_rs, self.yA)
        sumA = pd.concat([summarise_bundle_shapley(phiA, label="__all__"),
                          summarise_bundle_shapley(phiA, self.A["race3"])], ignore_index=True)
        ranks = rankings_from_summary(sumA)
        gB, gT = self.B["race3"].to_numpy(), self.test["race3"].to_numpy()
        selB, best_k = [], None
        allB = set_metrics(rollout(self.cB, policy_all())["probs"], self.yB, self.conf_rs)["top3_hit"].mean()
        for k in (1, 2, 3, 4, 5):
            r = rollout(self.cB, policy_shapley_per_dollar(ranks, gB, self.conf_rs, k))
            m = set_metrics(r["probs"], self.yB, self.conf_rs)
            selB.append({"k": k, "top3": m["top3_hit"].mean(), "cost": r["cost"].mean()})
        selB = pd.DataFrame(selB); ok = selB[selB.top3 >= allB - 0.01]
        best_k = int((ok.sort_values("cost") if len(ok) else selB.sort_values("top3", ascending=False)).iloc[0]["k"])
        rows = []
        for k in (1, 2, 3, 4, 5):
            r = rollout(self.cT, policy_shapley_per_dollar(ranks, gT, self.conf_rs, k))
            m = set_metrics(r["probs"], self.yT, self.conf_rs)
            rows.append({"family": "Shapley-per-dollar", "param": k, "top1": m["top1_hit"].mean(),
                         "top3": m["top3_hit"].mean(), "cost": r["cost"].mean()})
        sp = pd.DataFrame(rows)
        self.frontier = self._save("frontier_test", pd.concat([self.frontier[self.frontier.family != "Shapley-per-dollar"], sp], ignore_index=True))
        out["shapley_policy_selected_k"] = best_k
        out["shapley_policy_test"] = sp
        out["rankings"] = {g: [BUNDLE_NAMES[b] for b in r] for g, r in ranks.items()}
        out["actionability"] = actionability(infoT["values"], infoT["phi"], len(self.yT))

        # C. site-shift Shapley (Wu, Wu & Zou)
        full = frozenset({1, 2, 3, 4})
        covT = set_metrics(self.cT.probs[full], self.yT, self.conf_full)["covered"].astype(float)
        covE = set_metrics(self.cE.probs[full], self.yE, self.conf_full)["covered"].astype(float)
        ss = site_shift_shapley(self.test, self.eicu, covT, covE, n_boot=n_boot, seed=self.seed)
        out["site_shift"] = ss
        self._save("xai_site_shift_shapley", ss["table"])
        self.summary["xai"] = {"efficiency_error": out["efficiency_error"], "randomisation": out["randomisation"],
                               "actionability": out["actionability"], "shapley_policy_k": best_k,
                               "site_shift": {k: v for k, v in ss.items() if k != "table"}}
        return out

    # ------------------------------------------------------------------ 13. A — periodic recertification over time
    def step_temporal(self):
        from .extensions import temporal_recertification
        tab = temporal_recertification(self.mimic, self.target_marginals, seed=self.seed)
        self.summary["temporal"] = tab.groupby("strategy")[["coverage", "mean_set_size"]].mean().round(4).to_dict()
        return {"temporal": self._save("temporal_recertification", tab)}

    # ------------------------------------------------------------------ 14. D — IPW beyond the fully-observed subset
    def step_ipw(self):
        from .extensions import ipw_weights, weighted_policy_table, weighted_label_mix
        w, diag = ipw_weights(self.test_all, seed=self.seed)
        assert len(w) == len(self.test)
        tab = weighted_policy_table(self.roll_T, self.conf_pc, self.yT, w, seed=self.seed)
        mix = weighted_label_mix(self.test["syndrome_label"], self.test_all["syndrome_label"], w)
        self.summary["ipw"] = diag
        self.ipw_w = w
        return {"ipw_policy": self._save("ipw_policy_table", tab), "ipw_label_mix": self._save("ipw_label_mix", mix), "diag": diag}

    # ------------------------------------------------------------------ 15. M — low-resource test menus
    def step_menus(self):
        from .extensions import test_menus
        tab, pl = test_menus(self.cB, self.yB, self.cT, self.yT, self.test["race3"].to_numpy(),
                             self.test["syndrome_label"].to_numpy(), self.classes)
        return {"menus": self._save("menus", tab), "menus_by_label": self._save("menus_by_label", pl)}

    # ------------------------------------------------------------------ 16. illustrative composite patient (aggregate-derived, no real patient)
    def step_vignette(self, syndromes=("Sepsis_Shock", "Acute_Cardiac")):
        """
        A COMPOSITE patient per syndrome: the median of every feature across all test patients with that label
        (an aggregate; it corresponds to no real person). Shows how the differential narrows as bundles are ordered.
        """
        from .xai import exact_shapley
        feats = self.est.feature_cols
        rows = []
        for syn in syndromes:
            grp = self.test[self.test["syndrome_label"] == syn]
            comp = grp[feats].median(numeric_only=True).to_frame().T
            comp["gender_num"] = float(round(grp["gender_num"].mean()))
            sizes = {}
            for k, S in enumerate([frozenset(), frozenset({1}), frozenset({1, 2}), frozenset({1, 2, 3}), frozenset({1, 2, 3, 4})]):
                p = self.est.predict_proba_subset(comp, S)[0]
                st = self.conf_rs.predict_set(p)
                order = sorted(st, key=lambda j: -p[j])
                rows.append({"composite": syn, "n_patients_in_median": len(grp), "bundles": k,
                             "set": ", ".join(f"{self.classes[j]} ({p[j]:.2f})" for j in order), "set_size": len(st),
                             "top1": self.classes[int(p.argmax())], "p_true": float(p[self.classes.index(syn)])})
            vals = {S: np.array([len(self.conf_rs.predict_set(self.est.predict_proba_subset(comp, S)[0]))], float)
                    for S in [frozenset(c) for r in range(5) for c in __import__("itertools").combinations([1, 2, 3, 4], r)]}
            phi = exact_shapley(vals, [1, 2, 3, 4])
            for b in [1, 2, 3, 4]:
                rows.append({"composite": syn, "bundles": f"shapley_{BUNDLE_NAMES[b]}", "set_size": float(-phi[b][0])})
        tab = pd.DataFrame(rows)
        return {"vignette": self._save("vignette_composite", tab)}

    # ------------------------------------------------------------------ all
    def run_all(self, verbose=True, steps=None):
        out = {}
        for step in steps or ["data", "fit", "select", "policies", "bootstrap", "disentangle", "fairness",
                     "transfer", "monitors", "label_budget", "equity", "xai", "temporal", "ipw", "menus"]:
            if verbose:
                print(f"[pipeline] {step} …", flush=True)
            out[step] = getattr(self, f"step_{step}")()
        sp = os.path.join(self.results_dir, "summary.json")
        if steps is not None and os.path.exists(sp):
            with open(sp) as f:
                merged = json.load(f)
            merged.update(self.summary)
            to_write = merged
        else:
            to_write = self.summary
        with open(sp, "w") as f:
            json.dump(to_write, f, indent=2, default=float)
        return out
