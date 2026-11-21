-- BigQuery SQL: Extract MIMIC-IV Adult ICU Cohort for Conformal Test Stewardship
-- Dataset: physionet-data.mimiciv_3_1_hosp & physionet-data.mimiciv_3_1_icu
--
-- Features:
--   1. Tier 0 (Free Baseline): Demographics + First-6h Triage Vitals
--   2. Tier 1-4 (Multiplexed Lab Bundles): EARLIEST value of each analyte in the first 24h
--   (v2: first ICU stay per admission; physiologic range filters on vitals)
--   3. Temporal Shift Split: anchor_year_group ('2008 - 2010', '2011 - 2013', etc.)
--   4. Fully-Observed Flag: Identifies stays with all core bundles drawn (for counterfactual eval)

WITH cohort AS (
  SELECT
    icu.subject_id,
    icu.hadm_id,
    icu.stay_id,
    icu.intime,
    pat.gender,
    adm.race,
    adm.insurance,
    adm.language,
    pat.anchor_age + (EXTRACT(YEAR FROM adm.admittime) - pat.anchor_year) AS age,
    pat.anchor_year_group,
    -- Map primary ICD-10/9 codes into 8 acute ICU syndromic categories
    CASE
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('A40', 'A41', '038') OR SUBSTR(diag.icd_code, 1, 4) IN ('R652', '9959') THEN 'Sepsis_Shock'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('I21', 'I20', '410') OR SUBSTR(diag.icd_code, 1, 5) IN ('I5021', 'I5023', 'I5031', 'I5033') THEN 'Acute_Cardiac'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('J96', 'J18', '518', '486') OR SUBSTR(diag.icd_code, 1, 4) IN ('J441', '4912') THEN 'Resp_Failure'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('N17', '584') THEN 'Acute_Kidney_Injury'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('K92', '578') OR SUBSTR(diag.icd_code, 1, 4) IN ('K250', 'K254', 'K260', 'K264') THEN 'GI_Bleed'
      WHEN SUBSTR(diag.icd_code, 1, 4) IN ('E101', 'E111', 'E131', '2501') THEN 'DKA_Metabolic'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('I63', 'I61', 'I60', '434', '431') THEN 'Acute_Neuro'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('I26', '415') THEN 'Pulmonary_Embolism'
      -- Open-world class: any other primary diagnosis. Lets the conformal set
      -- express "none of the 8 syndromes" instead of forcing a wrong in-set guess.
      ELSE 'Other'
    END AS syndrome_label
  FROM `physionet-data.mimiciv_3_1_icu.icustays` icu
  JOIN `physionet-data.mimiciv_3_1_hosp.patients` pat
    ON icu.subject_id = pat.subject_id
  JOIN `physionet-data.mimiciv_3_1_hosp.admissions` adm
    ON icu.hadm_id = adm.hadm_id
  JOIN `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` diag
    ON icu.hadm_id = diag.hadm_id AND diag.seq_num = 1
  WHERE pat.anchor_age >= 18
  -- One row per hospital admission: the FIRST ICU stay (later stays are not independent samples)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY icu.hadm_id ORDER BY icu.intime) = 1
),

filtered_cohort AS (
  -- Keep all 8 acute syndromes, plus a random ~15% subsample of 'Other' so the
  -- open-world class is represented without swamping the acute classes.
  SELECT * FROM cohort
  WHERE syndrome_label != 'Other'
     OR MOD(ABS(FARM_FINGERPRINT(CAST(stay_id AS STRING))), 100) < 15
),

-- Tier 0: Free Baseline Vitals (First 6 hours of ICU stay)
vitals AS (
  SELECT
    c.stay_id,
    AVG(CASE WHEN ce.itemid = 220045 AND ce.valuenum BETWEEN 20 AND 250 THEN ce.valuenum END) AS heart_rate,
    AVG(CASE WHEN ce.itemid IN (220179, 220050) AND ce.valuenum BETWEEN 40 AND 300 THEN ce.valuenum END) AS sbp,
    AVG(CASE WHEN ce.itemid IN (220210, 224690) AND ce.valuenum BETWEEN 4 AND 70 THEN ce.valuenum END) AS resp_rate,
    AVG(CASE WHEN ce.itemid = 220277 AND ce.valuenum BETWEEN 50 AND 100 THEN ce.valuenum END) AS spo2,
    AVG(CASE WHEN ce.itemid = 223761 AND ce.valuenum BETWEEN 85 AND 110 THEN ce.valuenum END) AS temp_f
  FROM filtered_cohort c
  JOIN `physionet-data.mimiciv_3_1_icu.chartevents` ce
    ON c.stay_id = ce.stay_id
  WHERE ce.charttime BETWEEN c.intime AND TIMESTAMP_ADD(c.intime, INTERVAL 6 HOUR)
    AND ce.itemid IN (220045, 220179, 220050, 220210, 224690, 220277, 223761)
  GROUP BY c.stay_id
),

-- Tiers 1-4: Multiplexed Lab Bundles (First 24 hours of ICU stay)
labs AS (
  SELECT
    c.stay_id,
    -- Bundle 1: Routine Chem / Heme (Low Cost, Fast)
    ARRAY_AGG(IF(le.itemid = 51301, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_wbc,
    ARRAY_AGG(IF(le.itemid = 51222, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_hemoglobin,
    ARRAY_AGG(IF(le.itemid = 51265, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_platelets,
    ARRAY_AGG(IF(le.itemid = 50983, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_sodium,
    ARRAY_AGG(IF(le.itemid = 50971, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_potassium,
    ARRAY_AGG(IF(le.itemid = 50912, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_creatinine,
    ARRAY_AGG(IF(le.itemid = 51006, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_bun,

    -- Bundle 2: Point-of-Care Blood Gas / Lactate (Moderate Cost, Very Fast TAT)
    ARRAY_AGG(IF(le.itemid = 50813, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b2_lactate,
    ARRAY_AGG(IF(le.itemid = 50820, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b2_ph_abg,
    ARRAY_AGG(IF(le.itemid = 50818, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b2_pco2,

    -- Bundle 3: Cardiac & Hepatic / Coag Panel (Higher Cost)
    ARRAY_AGG(IF(le.itemid = 51003, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b3_troponin_t,
    ARRAY_AGG(IF(le.itemid = 50885, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b3_bilirubin,
    ARRAY_AGG(IF(le.itemid = 50878, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b3_ast,
    ARRAY_AGG(IF(le.itemid = 51237, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b3_inr,

    -- Bundle 4: Organ-Specific / Metabolic & GI (High Cost / Targeted)
    ARRAY_AGG(IF(le.itemid = 50862, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b4_albumin,
    ARRAY_AGG(IF(le.itemid = 50956, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b4_lipase,
    ARRAY_AGG(IF(le.itemid = 50882, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b4_bicarbonate
  FROM filtered_cohort c
  JOIN `physionet-data.mimiciv_3_1_hosp.labevents` le
    ON c.hadm_id = le.hadm_id
  WHERE le.charttime BETWEEN c.intime AND TIMESTAMP_ADD(c.intime, INTERVAL 24 HOUR)
    AND le.itemid IN (
      51301, 51222, 51265, 50983, 50971, 50912, 51006,
      50813, 50820, 50818,
      51003, 50885, 50878, 51237,
      50862, 50956, 50882
    )
  GROUP BY c.stay_id
)

SELECT
  c.subject_id,
  c.hadm_id,
  c.stay_id,
  c.gender,
  c.race,
  c.insurance,
  c.language,
  c.age,
  c.anchor_year_group,
  c.syndrome_label,
  v.* EXCEPT(stay_id),
  l.* EXCEPT(stay_id),
  -- Flag stays where all 4 bundles have at least 1 observed lab (for counterfactual eval)
  CASE
    WHEN l.b1_wbc IS NOT NULL
     AND l.b2_lactate IS NOT NULL
     AND l.b3_troponin_t IS NOT NULL
     AND l.b4_bicarbonate IS NOT NULL
    THEN 1 ELSE 0
  END AS is_fully_observed
FROM filtered_cohort c
LEFT JOIN vitals v ON c.stay_id = v.stay_id
LEFT JOIN labs l ON c.stay_id = l.stay_id
WHERE v.heart_rate IS NOT NULL
ORDER BY c.anchor_year_group, c.intime;
