-- BigQuery SQL: EXTRA features for the MIMIC-IV cohort (experiment B, exploratory, not pre-registered).
-- One row per stay_id of the SAME cohort as extract_mimiciv_cohort.sql (cohort CTEs copied verbatim);
-- joined in Python on stay_id, so splits and labels are unchanged.
--
-- Added information, all available at or soon after ICU admission and NOT a treatment that reveals the diagnosis
-- (no vasopressors, ventilation, transfusion, antibiotics):
--   Free tier (bedside):  vitals min/max and MAP over the first 6 h; Glasgow Coma Scale components (min, first 6 h);
--                         urine output (first 6 h); ICU type and admission source; history from PRIOR admissions only.
--   Bundle 1 (chem/heme): + glucose, chloride, anion gap, hematocrit      (part of a basic metabolic panel / CBC)
--   Bundle 2 (gas):       + pO2, base excess
--   Bundle 3 (cardiac):   + D-dimer, NT-proBNP, CK-MB
--   Bundle 4 (metabolic): + ALT, alkaline phosphatase, calcium, magnesium, phosphate
-- Labs: EARLIEST value in the first 24 h, as in the main extract.

WITH cohort AS (
  SELECT
    icu.subject_id, icu.hadm_id, icu.stay_id, icu.intime, icu.first_careunit,
    adm.admittime, adm.admission_location,
    CASE
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('A40', 'A41', '038') OR SUBSTR(diag.icd_code, 1, 4) IN ('R652', '9959') THEN 'Sepsis_Shock'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('I21', 'I20', '410') OR SUBSTR(diag.icd_code, 1, 5) IN ('I5021', 'I5023', 'I5031', 'I5033') THEN 'Acute_Cardiac'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('J96', 'J18', '518', '486') OR SUBSTR(diag.icd_code, 1, 4) IN ('J441', '4912') THEN 'Resp_Failure'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('N17', '584') THEN 'Acute_Kidney_Injury'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('K92', '578') OR SUBSTR(diag.icd_code, 1, 4) IN ('K250', 'K254', 'K260', 'K264') THEN 'GI_Bleed'
      WHEN SUBSTR(diag.icd_code, 1, 4) IN ('E101', 'E111', 'E131', '2501') THEN 'DKA_Metabolic'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('I63', 'I61', 'I60', '434', '431') THEN 'Acute_Neuro'
      WHEN SUBSTR(diag.icd_code, 1, 3) IN ('I26', '415') THEN 'Pulmonary_Embolism'
      ELSE 'Other'
    END AS syndrome_label
  FROM `physionet-data.mimiciv_3_1_icu.icustays` icu
  JOIN `physionet-data.mimiciv_3_1_hosp.patients` pat ON icu.subject_id = pat.subject_id
  JOIN `physionet-data.mimiciv_3_1_hosp.admissions` adm ON icu.hadm_id = adm.hadm_id
  JOIN `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` diag ON icu.hadm_id = diag.hadm_id AND diag.seq_num = 1
  WHERE pat.anchor_age >= 18
  QUALIFY ROW_NUMBER() OVER (PARTITION BY icu.hadm_id ORDER BY icu.intime) = 1
),
filtered_cohort AS (
  SELECT * FROM cohort
  WHERE syndrome_label != 'Other' OR MOD(ABS(FARM_FINGERPRINT(CAST(stay_id AS STRING))), 100) < 15
),

vitals6 AS (
  SELECT c.stay_id,
    MIN(CASE WHEN ce.itemid = 220045 AND ce.valuenum BETWEEN 20 AND 250 THEN ce.valuenum END) AS hr_min,
    MAX(CASE WHEN ce.itemid = 220045 AND ce.valuenum BETWEEN 20 AND 250 THEN ce.valuenum END) AS hr_max,
    MIN(CASE WHEN ce.itemid IN (220179, 220050) AND ce.valuenum BETWEEN 40 AND 300 THEN ce.valuenum END) AS sbp_min,
    MAX(CASE WHEN ce.itemid IN (220179, 220050) AND ce.valuenum BETWEEN 40 AND 300 THEN ce.valuenum END) AS sbp_max,
    MIN(CASE WHEN ce.itemid IN (220052, 220181, 225312) AND ce.valuenum BETWEEN 20 AND 200 THEN ce.valuenum END) AS map_min,
    MAX(CASE WHEN ce.itemid IN (220210, 224690) AND ce.valuenum BETWEEN 4 AND 70 THEN ce.valuenum END) AS rr_max,
    MIN(CASE WHEN ce.itemid = 220277 AND ce.valuenum BETWEEN 50 AND 100 THEN ce.valuenum END) AS spo2_min,
    MIN(CASE WHEN ce.itemid = 223761 AND ce.valuenum BETWEEN 85 AND 110 THEN ce.valuenum END) AS temp_min,
    MAX(CASE WHEN ce.itemid = 223761 AND ce.valuenum BETWEEN 85 AND 110 THEN ce.valuenum END) AS temp_max,
    MIN(CASE WHEN ce.itemid = 220739 AND ce.valuenum BETWEEN 1 AND 4 THEN ce.valuenum END) AS gcs_eye_min,
    MIN(CASE WHEN ce.itemid = 223900 AND ce.valuenum BETWEEN 1 AND 5 THEN ce.valuenum END) AS gcs_verbal_min,
    MIN(CASE WHEN ce.itemid = 223901 AND ce.valuenum BETWEEN 1 AND 6 THEN ce.valuenum END) AS gcs_motor_min
  FROM filtered_cohort c
  JOIN `physionet-data.mimiciv_3_1_icu.chartevents` ce ON c.stay_id = ce.stay_id
  WHERE ce.charttime BETWEEN c.intime AND TIMESTAMP_ADD(c.intime, INTERVAL 6 HOUR)
    AND ce.itemid IN (220045, 220179, 220050, 220052, 220181, 225312, 220210, 224690, 220277, 223761, 220739, 223900, 223901)
  GROUP BY c.stay_id
),

urine6 AS (
  SELECT c.stay_id, SUM(IF(oe.value BETWEEN 0 AND 5000, oe.value, NULL)) AS urine_6h
  FROM filtered_cohort c
  JOIN `physionet-data.mimiciv_3_1_icu.outputevents` oe ON c.stay_id = oe.stay_id
  WHERE oe.charttime BETWEEN c.intime AND TIMESTAMP_ADD(c.intime, INTERVAL 6 HOUR)
    AND oe.itemid IN (226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227489)
  GROUP BY c.stay_id
),

labs AS (
  SELECT c.stay_id,
    ARRAY_AGG(IF(le.itemid = 50931, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_glucose,
    ARRAY_AGG(IF(le.itemid = 50902, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_chloride,
    ARRAY_AGG(IF(le.itemid = 50868, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_anion_gap,
    ARRAY_AGG(IF(le.itemid = 51221, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b1_hematocrit,
    ARRAY_AGG(IF(le.itemid = 50821, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b2_po2,
    ARRAY_AGG(IF(le.itemid = 50802, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b2_base_excess,
    ARRAY_AGG(IF(le.itemid IN (50915, 51196), le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b3_ddimer,
    ARRAY_AGG(IF(le.itemid = 50963, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b3_ntprobnp,
    ARRAY_AGG(IF(le.itemid = 50911, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b3_ckmb,
    ARRAY_AGG(IF(le.itemid = 50861, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b4_alt,
    ARRAY_AGG(IF(le.itemid = 50863, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b4_alp,
    ARRAY_AGG(IF(le.itemid = 50893, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b4_calcium,
    ARRAY_AGG(IF(le.itemid = 50960, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b4_magnesium,
    ARRAY_AGG(IF(le.itemid = 50970, le.valuenum, NULL) IGNORE NULLS ORDER BY le.charttime LIMIT 1)[SAFE_OFFSET(0)] AS b4_phosphate
  FROM filtered_cohort c
  JOIN `physionet-data.mimiciv_3_1_hosp.labevents` le ON c.hadm_id = le.hadm_id
  WHERE le.charttime BETWEEN c.intime AND TIMESTAMP_ADD(c.intime, INTERVAL 24 HOUR)
    AND le.itemid IN (50931, 50902, 50868, 51221, 50821, 50802, 50915, 51196, 50963, 50911, 50861, 50863, 50893, 50960, 50970)
  GROUP BY c.stay_id
),

-- History from PRIOR hospital admissions only (admittime strictly earlier) — known at ICU admission.
history AS (
  SELECT c.stay_id,
    COUNT(DISTINCT p.hadm_id) AS n_prior_admissions,
    MAX(IF(SUBSTR(d.icd_code,1,3) IN ('E10','E11','E13','250'), 1, 0))                AS hx_diabetes,
    MAX(IF(SUBSTR(d.icd_code,1,3) IN ('I50','428'), 1, 0))                            AS hx_heart_failure,
    MAX(IF(SUBSTR(d.icd_code,1,3) = 'I48' OR SUBSTR(d.icd_code,1,4) = '4273', 1, 0))  AS hx_atrial_fib,
    MAX(IF(SUBSTR(d.icd_code,1,3) IN ('I63','I61','I60','434','431','430'), 1, 0))    AS hx_stroke,
    MAX(IF(SUBSTR(d.icd_code,1,3) IN ('J44','491','492','496'), 1, 0))                AS hx_copd,
    MAX(IF(SUBSTR(d.icd_code,1,3) IN ('N18','585'), 1, 0))                            AS hx_ckd,
    MAX(IF(SUBSTR(d.icd_code,1,3) IN ('K70','K74') OR SUBSTR(d.icd_code,1,4) IN ('5712','5715','5716'), 1, 0)) AS hx_liver,
    MAX(IF((d.icd_version = 10 AND SUBSTR(d.icd_code,1,1) = 'C')
        OR (d.icd_version = 9 AND SAFE_CAST(SUBSTR(d.icd_code,1,3) AS INT64) BETWEEN 140 AND 208), 1, 0)) AS hx_cancer,
    MAX(IF(SUBSTR(d.icd_code,1,3) IN ('I26','I82','415') OR SUBSTR(d.icd_code,1,4) = '4534', 1, 0)) AS hx_vte,
    MAX(IF(SUBSTR(d.icd_code,1,3) IN ('K92','578'), 1, 0))                            AS hx_gi_bleed
  FROM filtered_cohort c
  JOIN `physionet-data.mimiciv_3_1_hosp.admissions` p ON p.subject_id = c.subject_id AND p.admittime < c.admittime
  JOIN `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` d ON d.hadm_id = p.hadm_id
  GROUP BY c.stay_id
)

SELECT
  c.stay_id,
  CASE
    WHEN c.first_careunit LIKE '%(MICU/SICU)%' THEN 'mixed'
    WHEN c.first_careunit LIKE '%(MICU)%' THEN 'medical'
    WHEN c.first_careunit LIKE '%(CCU)%' THEN 'cardiac'
    WHEN c.first_careunit LIKE '%(CVICU)%' THEN 'cardiac_surgical'
    WHEN c.first_careunit LIKE '%(SICU)%' OR c.first_careunit LIKE '%TSICU%' THEN 'surgical'
    WHEN c.first_careunit LIKE 'Neuro%' THEN 'neuro'
    ELSE 'other'
  END AS icu_type,
  CASE
    WHEN c.admission_location IN ('EMERGENCY ROOM', 'WALK-IN/SELF REFERRAL') THEN 'ed'
    WHEN c.admission_location IN ('TRANSFER FROM HOSPITAL', 'TRANSFER FROM SKILLED NURSING FACILITY') THEN 'transfer'
    WHEN c.admission_location IN ('PROCEDURE SITE', 'PACU', 'AMBULATORY SURGERY TRANSFER') THEN 'procedure'
    ELSE 'other'
  END AS admit_source,
  v.* EXCEPT(stay_id),
  u.urine_6h,
  l.* EXCEPT(stay_id),
  COALESCE(h.n_prior_admissions, 0) AS n_prior_admissions,
  COALESCE(h.hx_diabetes, 0) AS hx_diabetes, COALESCE(h.hx_heart_failure, 0) AS hx_heart_failure,
  COALESCE(h.hx_atrial_fib, 0) AS hx_atrial_fib, COALESCE(h.hx_stroke, 0) AS hx_stroke, COALESCE(h.hx_copd, 0) AS hx_copd,
  COALESCE(h.hx_ckd, 0) AS hx_ckd, COALESCE(h.hx_liver, 0) AS hx_liver, COALESCE(h.hx_cancer, 0) AS hx_cancer,
  COALESCE(h.hx_vte, 0) AS hx_vte, COALESCE(h.hx_gi_bleed, 0) AS hx_gi_bleed
FROM filtered_cohort c
LEFT JOIN vitals6 v ON c.stay_id = v.stay_id
LEFT JOIN urine6 u ON c.stay_id = u.stay_id
LEFT JOIN labs l ON c.stay_id = l.stay_id
LEFT JOIN history h ON c.stay_id = h.stay_id;
