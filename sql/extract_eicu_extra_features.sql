-- BigQuery SQL: EXTRA features for the eICU cohort (experiment B), same columns as extract_mimiciv_extra_features.sql.
-- One row per stay_id of the SAME cohort as extract_eicu_cohort.sql (cohort CTEs copied verbatim).
-- Not available in eICU (left NULL): D-dimer, NT-proBNP (eICU reports BNP, a different assay), prior-admission count.
-- History comes from the clinician-entered past-history table (first 24 h) rather than prior billing codes.

WITH base AS (
  SELECT
    p.patientunitstayid AS stay_id, p.uniquepid AS subject_id, p.unittype, p.unitadmitsource,
    CASE
      WHEN LOWER(p.apacheadmissiondx) LIKE 'sepsis,%'                                   THEN 'Sepsis_Shock'
      WHEN LOWER(p.apacheadmissiondx) LIKE 'bleeding%gi%'
        OR LOWER(p.apacheadmissiondx) LIKE 'bleeding-variceal%'                         THEN 'GI_Bleed'
      WHEN LOWER(p.apacheadmissiondx) LIKE 'cva,%'
        OR LOWER(p.apacheadmissiondx) LIKE '%intracranial%'
        OR LOWER(p.apacheadmissiondx) LIKE 'subarachnoid%'                              THEN 'Acute_Neuro'
      WHEN LOWER(p.apacheadmissiondx) LIKE 'infarction, acute myocardial%'
        OR LOWER(p.apacheadmissiondx) LIKE 'chf,%'
        OR LOWER(p.apacheadmissiondx) LIKE 'angina, unstable%'
        OR LOWER(p.apacheadmissiondx) = 'shock, cardiogenic'                            THEN 'Acute_Cardiac'
      WHEN LOWER(p.apacheadmissiondx) LIKE 'pneumonia,%'
        OR LOWER(p.apacheadmissiondx) LIKE 'arrest, respiratory%'
        OR LOWER(p.apacheadmissiondx) LIKE 'ards-%'
        OR LOWER(p.apacheadmissiondx) = 'emphysema/bronchitis'                          THEN 'Resp_Failure'
      WHEN LOWER(p.apacheadmissiondx) = 'renal failure, acute'                          THEN 'Acute_Kidney_Injury'
      WHEN LOWER(p.apacheadmissiondx) = 'diabetic ketoacidosis'                         THEN 'DKA_Metabolic'
      WHEN LOWER(p.apacheadmissiondx) = 'embolus, pulmonary'                            THEN 'Pulmonary_Embolism'
      ELSE 'Other'
    END AS syndrome_label
  FROM `physionet-data.eicu_crd.patient` p
  JOIN `physionet-data.eicu_crd.hospital` h ON p.hospitalid = h.hospitalid
  WHERE SAFE_CAST(REGEXP_REPLACE(p.age, '[^0-9]', '') AS INT64) >= 18
    AND p.unitvisitnumber = 1
  QUALIFY ROW_NUMBER() OVER (PARTITION BY p.uniquepid ORDER BY p.hospitaladmitoffset DESC, p.patientunitstayid) = 1
),
filtered AS (
  SELECT * FROM base
  WHERE syndrome_label != 'Other' OR MOD(ABS(FARM_FINGERPRINT(CAST(stay_id AS STRING))), 100) < 15
),

vp AS (
  SELECT v.patientunitstayid AS stay_id,
    MIN(IF(v.heartrate BETWEEN 20 AND 250, v.heartrate, NULL))                AS hr_min,
    MAX(IF(v.heartrate BETWEEN 20 AND 250, v.heartrate, NULL))                AS hr_max,
    MIN(IF(v.systemicsystolic BETWEEN 40 AND 300, v.systemicsystolic, NULL))  AS sbp_min_art,
    MAX(IF(v.systemicsystolic BETWEEN 40 AND 300, v.systemicsystolic, NULL))  AS sbp_max_art,
    MIN(IF(v.systemicmean BETWEEN 20 AND 200, v.systemicmean, NULL))          AS map_min_art,
    MAX(IF(v.respiration BETWEEN 4 AND 70, v.respiration, NULL))              AS rr_max,
    MIN(IF(v.sao2 BETWEEN 50 AND 100, v.sao2, NULL))                          AS spo2_min,
    MIN(IF(v.temperature BETWEEN 30 AND 43, v.temperature, NULL)) * 9 / 5 + 32 AS temp_min,
    MAX(IF(v.temperature BETWEEN 30 AND 43, v.temperature, NULL)) * 9 / 5 + 32 AS temp_max
  FROM `physionet-data.eicu_crd.vitalperiodic` v
  JOIN filtered f ON v.patientunitstayid = f.stay_id
  WHERE v.observationoffset BETWEEN 0 AND 360
  GROUP BY 1
),
va AS (
  SELECT a.patientunitstayid AS stay_id,
    MIN(IF(a.noninvasivesystolic BETWEEN 40 AND 300, a.noninvasivesystolic, NULL)) AS sbp_min_nibp,
    MAX(IF(a.noninvasivesystolic BETWEEN 40 AND 300, a.noninvasivesystolic, NULL)) AS sbp_max_nibp,
    MIN(IF(a.noninvasivemean BETWEEN 20 AND 200, a.noninvasivemean, NULL))         AS map_min_nibp
  FROM `physionet-data.eicu_crd.vitalaperiodic` a
  JOIN filtered f ON a.patientunitstayid = f.stay_id
  WHERE a.observationoffset BETWEEN 0 AND 360
  GROUP BY 1
),
gcs AS (
  SELECT n.patientunitstayid AS stay_id,
    MIN(IF(n.nursingchartcelltypevalname = 'Eyes'   AND SAFE_CAST(n.nursingchartvalue AS FLOAT64) BETWEEN 1 AND 4, SAFE_CAST(n.nursingchartvalue AS FLOAT64), NULL)) AS gcs_eye_min,
    MIN(IF(n.nursingchartcelltypevalname = 'Verbal' AND SAFE_CAST(n.nursingchartvalue AS FLOAT64) BETWEEN 1 AND 5, SAFE_CAST(n.nursingchartvalue AS FLOAT64), NULL)) AS gcs_verbal_min,
    MIN(IF(n.nursingchartcelltypevalname = 'Motor'  AND SAFE_CAST(n.nursingchartvalue AS FLOAT64) BETWEEN 1 AND 6, SAFE_CAST(n.nursingchartvalue AS FLOAT64), NULL)) AS gcs_motor_min
  FROM `physionet-data.eicu_crd.nursecharting` n
  JOIN filtered f ON n.patientunitstayid = f.stay_id
  WHERE n.nursingchartoffset BETWEEN 0 AND 360
    AND n.nursingchartcelltypevallabel = 'Glasgow coma score'
    AND n.nursingchartcelltypevalname IN ('Eyes', 'Verbal', 'Motor')
  GROUP BY 1
),
urine AS (
  SELECT io.patientunitstayid AS stay_id, SUM(IF(io.cellvaluenumeric BETWEEN 0 AND 5000, io.cellvaluenumeric, NULL)) AS urine_6h
  FROM `physionet-data.eicu_crd.intakeoutput` io
  JOIN filtered f ON io.patientunitstayid = f.stay_id
  WHERE io.intakeoutputoffset BETWEEN 0 AND 360
    AND io.celllabel IN ('Urine', 'URINE CATHETER', 'Urinary Catheter Output: Indwelling/Continuous Ure', 'Voided Amount',
                         'Foley cath', 'Foley', 'foley', 'Output (mL)-External Urinary Catheter',
                         'Urinary Catheter Output: Indwelling/Continuous Sup', 'Urine, void:', 'Urine Output-Foley',
                         'Urinary Catheter Output: Straight/Intermittent Ure')
  GROUP BY 1
),
labs AS (
  SELECT l.patientunitstayid AS stay_id,
    ARRAY_AGG(IF(l.labname = 'glucose', l.labresult, NULL)        IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_glucose,
    ARRAY_AGG(IF(l.labname = 'chloride', l.labresult, NULL)       IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_chloride,
    ARRAY_AGG(IF(l.labname = 'anion gap', l.labresult, NULL)      IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_anion_gap,
    ARRAY_AGG(IF(l.labname = 'Hct', l.labresult, NULL)            IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_hematocrit,
    ARRAY_AGG(IF(l.labname = 'paO2', l.labresult, NULL)           IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b2_po2,
    ARRAY_AGG(IF(l.labname = 'Base Excess', l.labresult, NULL)    IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b2_base_excess,
    CAST(NULL AS FLOAT64) AS b3_ddimer,
    CAST(NULL AS FLOAT64) AS b3_ntprobnp,
    ARRAY_AGG(IF(l.labname = 'CPK-MB', l.labresult, NULL)         IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b3_ckmb,
    ARRAY_AGG(IF(l.labname = 'ALT (SGPT)', l.labresult, NULL)     IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b4_alt,
    ARRAY_AGG(IF(l.labname = 'alkaline phos.', l.labresult, NULL) IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b4_alp,
    ARRAY_AGG(IF(l.labname = 'calcium', l.labresult, NULL)        IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b4_calcium,
    ARRAY_AGG(IF(l.labname = 'magnesium', l.labresult, NULL)      IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b4_magnesium,
    ARRAY_AGG(IF(l.labname = 'phosphate', l.labresult, NULL)      IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b4_phosphate
  FROM `physionet-data.eicu_crd.lab` l
  JOIN filtered f ON l.patientunitstayid = f.stay_id
  WHERE l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY l.patientunitstayid
),
history AS (
  SELECT ph.patientunitstayid AS stay_id,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%diabetes%', 1, 0))                                         AS hx_diabetes,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%congestive heart failure%', 1, 0))                         AS hx_heart_failure,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%atrial fibrillation%', 1, 0))                              AS hx_atrial_fib,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%stroke%', 1, 0))                                           AS hx_stroke,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%copd%', 1, 0))                                             AS hx_copd,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%renal insufficiency%'
        OR LOWER(ph.pasthistorypath) LIKE '%renal failure%', 1, 0))                                    AS hx_ckd,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%cirrhosis%', 1, 0))                                        AS hx_liver,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%cancer%', 1, 0))                                           AS hx_cancer,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%venous thrombosis%'
        OR LOWER(ph.pasthistorypath) LIKE '%pulmonary embolism%', 1, 0))                               AS hx_vte,
    MAX(IF(LOWER(ph.pasthistorypath) LIKE '%gi bleed%', 1, 0))                                         AS hx_gi_bleed
  FROM `physionet-data.eicu_crd.pasthistory` ph
  JOIN filtered f ON ph.patientunitstayid = f.stay_id
  WHERE ph.pasthistoryoffset <= 1440
  GROUP BY 1
)

SELECT
  f.stay_id,
  CASE
    WHEN f.unittype = 'Med-Surg ICU' THEN 'mixed'
    WHEN f.unittype = 'MICU' THEN 'medical'
    WHEN f.unittype IN ('CCU-CTICU', 'Cardiac ICU') THEN 'cardiac'
    WHEN f.unittype IN ('CSICU', 'CTICU') THEN 'cardiac_surgical'
    WHEN f.unittype = 'SICU' THEN 'surgical'
    WHEN f.unittype = 'Neuro ICU' THEN 'neuro'
    ELSE 'other'
  END AS icu_type,
  CASE
    WHEN f.unitadmitsource IN ('Emergency Department', 'Chest Pain Center') THEN 'ed'
    WHEN f.unitadmitsource IN ('Other Hospital') THEN 'transfer'
    WHEN f.unitadmitsource IN ('Operating Room', 'Recovery Room', 'PACU') THEN 'procedure'
    ELSE 'other'
  END AS admit_source,
  vp.hr_min, vp.hr_max,
  COALESCE(LEAST(vp.sbp_min_art, va.sbp_min_nibp), vp.sbp_min_art, va.sbp_min_nibp)       AS sbp_min,
  COALESCE(GREATEST(vp.sbp_max_art, va.sbp_max_nibp), vp.sbp_max_art, va.sbp_max_nibp)    AS sbp_max,
  COALESCE(LEAST(vp.map_min_art, va.map_min_nibp), vp.map_min_art, va.map_min_nibp)       AS map_min,
  vp.rr_max, vp.spo2_min, vp.temp_min, vp.temp_max,
  g.gcs_eye_min, g.gcs_verbal_min, g.gcs_motor_min,
  u.urine_6h,
  l.* EXCEPT(stay_id),
  CAST(NULL AS INT64) AS n_prior_admissions,
  COALESCE(h.hx_diabetes, 0) AS hx_diabetes, COALESCE(h.hx_heart_failure, 0) AS hx_heart_failure,
  COALESCE(h.hx_atrial_fib, 0) AS hx_atrial_fib, COALESCE(h.hx_stroke, 0) AS hx_stroke, COALESCE(h.hx_copd, 0) AS hx_copd,
  COALESCE(h.hx_ckd, 0) AS hx_ckd, COALESCE(h.hx_liver, 0) AS hx_liver, COALESCE(h.hx_cancer, 0) AS hx_cancer,
  COALESCE(h.hx_vte, 0) AS hx_vte, COALESCE(h.hx_gi_bleed, 0) AS hx_gi_bleed
FROM filtered f
LEFT JOIN vp ON f.stay_id = vp.stay_id
LEFT JOIN va ON f.stay_id = va.stay_id
LEFT JOIN gcs g ON f.stay_id = g.stay_id
LEFT JOIN urine u ON f.stay_id = u.stay_id
LEFT JOIN labs l ON f.stay_id = l.stay_id
LEFT JOIN history h ON f.stay_id = h.stay_id;
