"""
Synthea COVID-19 (10k) loader → the project's canonical cohort schema.

Cohort  : inpatient encounters whose reason is COVID-19 (2020).
Features: vitals + labs observed on the ADMISSION DAY only (no look-ahead).
Label   : dominant in-hospital complication, assigned by a severity hierarchy
          (complications co-occur, so we take the most severe as the primary target).
Temporal: admission month ("2020-03", "2020-04", ...) → `anchor_year_group`.

Output columns match what ddx_estimator / bandit_stewardship expect, so the rest
of the pipeline is unchanged from the MIMIC-IV version.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- label hierarchy
# Most severe / most specific first. A patient with ARDS *and* sepsis is labelled ARDS.
COMPLICATION_HIERARCHY = [
    ("ARDS",            ["Acute respiratory distress syndrome (disorder)"]),
    ("Sepsis",          ["Septic shock (disorder)", "Sepsis caused by virus (disorder)"]),
    ("Organ_Injury",    ["Injury of heart (disorder)", "Heart failure (disorder)", "Injury of kidney (disorder)"]),
    ("Thromboembolic",  ["Acute pulmonary embolism (disorder)", "Acute deep venous thrombosis (disorder)",
                         "Acquired coagulation disorder (disorder)"]),
    ("Resp_Failure",    ["Acute respiratory failure (disorder)"]),
]
OTHER_LABEL = "Other"  # pneumonia / hypoxemia only, or no coded complication

# ---------------------------------------------------------------- observation map
VITALS = {
    "heart_rate": "Heart rate",
    "sbp":        "Systolic Blood Pressure",
    "dbp":        "Diastolic Blood Pressure",
    "resp_rate":  "Respiratory rate",
    "spo2":       "Oxygen saturation in Arterial blood",
    "temp_c":     "Body temperature",
    "weight_kg":  "Body Weight",
}
BUNDLES = {
    # Bundle 1 — routine CBC / BMP            (~$15, fast)
    "b1_wbc":          "Leukocytes [#/volume] in Blood by Automated count",
    "b1_hemoglobin":   "Hemoglobin [Mass/volume] in Blood",
    "b1_platelets":    "Platelets [#/volume] in Blood by Automated count",
    "b1_lymphocytes":  "Lymphocytes [#/volume] in Blood by Automated count",
    "b1_neutrophils":  "Neutrophils [#/volume] in Blood by Automated count",
    "b1_sodium":       "Sodium [Moles/volume] in Serum or Plasma",
    "b1_potassium":    "Potassium [Moles/volume] in Serum or Plasma",
    "b1_creatinine":   "Creatinine [Mass/volume] in Serum or Plasma",
    "b1_bun":          "Urea nitrogen [Mass/volume] in Serum or Plasma",
    "b1_glucose":      "Glucose [Mass/volume] in Serum or Plasma",
    # Bundle 2 — inflammatory markers          (~$35)
    "b2_crp":          "C reactive protein [Mass/volume] in Serum or Plasma",
    "b2_ferritin":     "Ferritin [Mass/volume] in Serum or Plasma",
    "b2_procalcitonin":"Procalcitonin [Mass/volume] in Serum or Plasma",
    "b2_ldh":          "Lactate dehydrogenase [Enzymatic activity/volume] in Serum or Plasma by Lactate to pyruvate reaction",
    # Bundle 3 — cardiac / coagulation         (~$65)
    "b3_troponin_i":   "Troponin I.cardiac [Mass/volume] in Serum or Plasma by High sensitivity method",
    "b3_ck":           "Creatine kinase [Enzymatic activity/volume] in Serum or Plasma",
    "b3_ddimer":       "Fibrin D-dimer FEU [Mass/volume] in Platelet poor plasma",
    "b3_inr":          "INR in Platelet poor plasma by Coagulation assay",
    "b3_pt":           "Prothrombin time (PT)",
    # Bundle 4 — arterial blood gas            (~$90, requires arterial stick)
    "b4_ph_abg":       "pH of Arterial blood",
    "b4_pco2":         "Carbon dioxide [Partial pressure] in Arterial blood",
    "b4_po2":          "Oxygen [Partial pressure] in Arterial blood",
    "b4_bicarb":       "Bicarbonate [Moles/volume] in Arterial blood",
    "b4_fio2":         "Oxygen/Inspired gas setting [Volume Fraction] Ventilator",
}
DESC_TO_COL = {v: k for k, v in {**VITALS, **BUNDLES}.items()}
BUNDLE_REP = {1: "b1_wbc", 2: "b2_crp", 3: "b3_troponin_i", 4: "b4_ph_abg"}  # one representative per bundle


def _naive(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s, utc=True, errors="coerce")
    return s.dt.tz_localize(None)


def load_synthea_covid_cohort(csv_dir: str, verbose: bool = True) -> pd.DataFrame:
    enc = pd.read_csv(os.path.join(csv_dir, "encounters.csv"))
    pat = pd.read_csv(os.path.join(csv_dir, "patients.csv"))
    con = pd.read_csv(os.path.join(csv_dir, "conditions.csv"))
    obs = pd.read_csv(os.path.join(csv_dir, "observations.csv"),
                      usecols=["DATE", "ENCOUNTER", "DESCRIPTION", "VALUE"])

    enc["START"] = _naive(enc["START"]); enc["STOP"] = _naive(enc["STOP"])
    con["START"] = _naive(con["START"])
    obs["DATE"]  = _naive(obs["DATE"])

    # ---- cohort: inpatient COVID-19 admissions
    ip = enc[(enc["ENCOUNTERCLASS"] == "inpatient") & (enc["REASONDESCRIPTION"] == "COVID-19")].copy()
    ip = ip.rename(columns={"Id": "encounter_id", "PATIENT": "patient_id"})
    ip["admit_date"] = ip["START"].dt.normalize()

    # ---- demographics
    pat["BIRTHDATE"] = pd.to_datetime(pat["BIRTHDATE"])
    ip = ip.merge(pat[["Id", "BIRTHDATE", "GENDER", "RACE"]], left_on="patient_id", right_on="Id", how="left")
    ip["age"] = ((ip["START"] - ip["BIRTHDATE"]).dt.days / 365.25).round(1)
    ip["gender"] = ip["GENDER"]
    ip["gender_num"] = (ip["GENDER"] == "M").astype(int)
    ip["anchor_year_group"] = ip["START"].dt.strftime("%Y-%m")

    # ---- admission-day observations only (no look-ahead into the stay)
    o = obs[obs["ENCOUNTER"].isin(ip["encounter_id"]) & obs["DESCRIPTION"].isin(DESC_TO_COL)].copy()
    o = o.merge(ip[["encounter_id", "admit_date"]], left_on="ENCOUNTER", right_on="encounter_id")
    o = o[o["DATE"].dt.normalize() == o["admit_date"]]
    o["VALUE"] = pd.to_numeric(o["VALUE"], errors="coerce")
    o["col"] = o["DESCRIPTION"].map(DESC_TO_COL)
    wide = o.pivot_table(index="encounter_id", columns="col", values="VALUE", aggfunc="mean")
    for c in list(VITALS) + list(BUNDLES):
        if c not in wide.columns:
            wide[c] = np.nan
    ip = ip.merge(wide[list(VITALS) + list(BUNDLES)], left_on="encounter_id", right_index=True, how="left")

    # ---- label: dominant complication coded during this encounter
    c = con[con["ENCOUNTER"].isin(ip["encounter_id"])]
    desc_sets = c.groupby("ENCOUNTER")["DESCRIPTION"].apply(set)

    def dominant(enc_id):
        s = desc_sets.get(enc_id, set())
        for label, descs in COMPLICATION_HIERARCHY:
            if s & set(descs):
                return label
        return OTHER_LABEL

    ip["syndrome_label"] = ip["encounter_id"].map(dominant)

    # ---- leakage audit: when does the labelled complication start relative to admission?
    if verbose:
        first = c.merge(ip[["encounter_id", "START"]].rename(columns={"START": "ADMIT"}),
                        left_on="ENCOUNTER", right_on="encounter_id")
        first["onset_h"] = (first["START"] - first["ADMIT"]).dt.total_seconds() / 3600
        hier = {d: lab for lab, ds in COMPLICATION_HIERARCHY for d in ds}
        first["label"] = first["DESCRIPTION"].map(hier)
        audit = first.dropna(subset=["label"]).groupby("label")["onset_h"].describe()[["count", "25%", "50%", "75%"]]
        print("Complication onset (hours after admission) — labels should start AFTER the admission-day labs:")
        print(audit.round(1).to_string(), "\n")

    # ---- fully-observed flag (all 4 bundles drawn on admission day)
    ip["is_fully_observed"] = ip[list(BUNDLE_REP.values())].notna().all(axis=1).astype(int)

    cols = (["encounter_id", "patient_id", "gender", "gender_num", "age", "RACE", "anchor_year_group", "syndrome_label"]
            + list(VITALS) + list(BUNDLES) + ["is_fully_observed"])
    out = ip[cols].dropna(subset=["heart_rate"]).sort_values(["anchor_year_group", "encounter_id"]).reset_index(drop=True)

    if verbose:
        print(f"Cohort: {len(out)} COVID-19 admissions   fully-observed on admission day: {out['is_fully_observed'].sum()}")
        print("Label distribution:\n" + out["syndrome_label"].value_counts().to_string())
        print("\nBundle availability on admission day:")
        for b, rep in BUNDLE_REP.items():
            print(f"  B{b}: {out[rep].notna().mean():.1%}")
    return out


if __name__ == "__main__":
    import sys
    d = sys.argv[1]
    df = load_synthea_covid_cohort(d)
    out = sys.argv[2] if len(sys.argv) > 2 else "data/synthea_covid_cohort.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nwrote {out}  shape={df.shape}")
