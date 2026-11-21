-- BigQuery SQL: eICU-CRD cohort in the SAME schema as extract_mimiciv_cohort.sql,
-- plus `site_region` and `hospital_id` so the pipeline can be *re-certified* per region / hospital.
-- Dataset: physionet-data.eicu_crd
--
-- v2 (post-review):
--   * APACHE admission-dx mapping rebuilt from the actual string vocabulary, aligned with the MIMIC ICD groups
--     (GI bleeds no longer fall into Neuro via '%hemorrhage%'; 'non-cardiogenic' ARDS no longer hits Cardiac)
--   * SBP: arterial line (vitalPeriodic) COALESCE non-invasive cuff (vitalAperiodic) — arterial-only was 70 % missing
--   * Temperature: vitalPeriodic COALESCE nurse charting, units normalised, physiologic range filtered
--   * Labs: EARLIEST value in the first 24 h (matches the MIMIC extract)
--   * One row per patient: first unit stay of the first hospital stay

WITH base AS (
  SELECT
    p.patientunitstayid              AS stay_id,
    p.patienthealthsystemstayid      AS hadm_id,
    p.uniquepid                      AS subject_id,
    p.hospitalid                     AS hospital_id,
    h.region                         AS site_region,
    p.gender,
    p.ethnicity                      AS race,
    SAFE_CAST(REGEXP_REPLACE(p.age, '[^0-9]', '') AS INT64) AS age,   -- '> 89' -> 89
    CAST(p.hospitaldischargeyear AS STRING) AS anchor_year_group,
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
  WHERE syndrome_label != 'Other'
     OR MOD(ABS(FARM_FINGERPRINT(CAST(stay_id AS STRING))), 100) < 15
),

-- Tier 0: first-6h vitals (offsets in minutes from unit admit)
vp AS (
  SELECT v.patientunitstayid AS stay_id,
    AVG(IF(v.heartrate BETWEEN 20 AND 250, v.heartrate, NULL))                AS heart_rate,
    AVG(IF(v.systemicsystolic BETWEEN 40 AND 300, v.systemicsystolic, NULL))  AS sbp_art,
    AVG(IF(v.respiration BETWEEN 4 AND 70, v.respiration, NULL))              AS resp_rate,
    AVG(IF(v.sao2 BETWEEN 50 AND 100, v.sao2, NULL))                          AS spo2,
    AVG(IF(v.temperature BETWEEN 30 AND 43, v.temperature, NULL))             AS temp_c_vp
  FROM `physionet-data.eicu_crd.vitalperiodic` v
  JOIN filtered f ON v.patientunitstayid = f.stay_id
  WHERE v.observationoffset BETWEEN 0 AND 360
  GROUP BY 1
),
va AS (
  SELECT a.patientunitstayid AS stay_id,
    AVG(IF(a.noninvasivesystolic BETWEEN 40 AND 300, a.noninvasivesystolic, NULL)) AS sbp_nibp
  FROM `physionet-data.eicu_crd.vitalaperiodic` a
  JOIN filtered f ON a.patientunitstayid = f.stay_id
  WHERE a.observationoffset BETWEEN 0 AND 360
  GROUP BY 1
),
nc AS (
  SELECT n.patientunitstayid AS stay_id,
    AVG(CASE
          WHEN n.nursingchartcelltypevalname = 'Temperature (C)' THEN SAFE_CAST(n.nursingchartvalue AS FLOAT64)
          WHEN n.nursingchartcelltypevalname = 'Temperature (F)' THEN (SAFE_CAST(n.nursingchartvalue AS FLOAT64) - 32) * 5 / 9
        END) AS temp_c_nc
  FROM `physionet-data.eicu_crd.nursecharting` n
  JOIN filtered f ON n.patientunitstayid = f.stay_id
  WHERE n.nursingchartoffset BETWEEN 0 AND 360
    AND n.nursingchartcelltypevalname IN ('Temperature (C)', 'Temperature (F)')
  GROUP BY 1
),

-- Bundles 1-4: EARLIEST value in the first 24h, same analytes / column names as the MIMIC extract
labs AS (
  SELECT
    l.patientunitstayid AS stay_id,
    ARRAY_AGG(IF(l.labname = 'WBC x 1000', l.labresult, NULL)       IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_wbc,
    ARRAY_AGG(IF(l.labname = 'Hgb', l.labresult, NULL)              IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_hemoglobin,
    ARRAY_AGG(IF(l.labname = 'platelets x 1000', l.labresult, NULL) IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_platelets,
    ARRAY_AGG(IF(l.labname = 'sodium', l.labresult, NULL)           IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_sodium,
    ARRAY_AGG(IF(l.labname = 'potassium', l.labresult, NULL)        IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_potassium,
    ARRAY_AGG(IF(l.labname = 'creatinine', l.labresult, NULL)       IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_creatinine,
    ARRAY_AGG(IF(l.labname = 'BUN', l.labresult, NULL)              IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b1_bun,
    ARRAY_AGG(IF(l.labname = 'lactate', l.labresult, NULL)          IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b2_lactate,
    ARRAY_AGG(IF(l.labname = 'pH', l.labresult, NULL)               IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b2_ph_abg,
    ARRAY_AGG(IF(l.labname = 'paCO2', l.labresult, NULL)            IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b2_pco2,
    ARRAY_AGG(IF(l.labname = 'troponin - T', l.labresult, NULL)     IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b3_troponin_t,
    ARRAY_AGG(IF(l.labname = 'total bilirubin', l.labresult, NULL)  IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b3_bilirubin,
    ARRAY_AGG(IF(l.labname = 'AST (SGOT)', l.labresult, NULL)       IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b3_ast,
    ARRAY_AGG(IF(l.labname = 'PT - INR', l.labresult, NULL)         IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b3_inr,
    ARRAY_AGG(IF(l.labname = 'albumin', l.labresult, NULL)          IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b4_albumin,
    ARRAY_AGG(IF(l.labname = 'lipase', l.labresult, NULL)           IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b4_lipase,
    ARRAY_AGG(IF(l.labname = 'bicarbonate', l.labresult, NULL)      IGNORE NULLS ORDER BY l.labresultoffset LIMIT 1)[SAFE_OFFSET(0)] AS b4_bicarbonate
  FROM `physionet-data.eicu_crd.lab` l
  JOIN filtered f ON l.patientunitstayid = f.stay_id
  WHERE l.labresultoffset BETWEEN 0 AND 1440
  GROUP BY l.patientunitstayid
)

SELECT
  f.subject_id, f.hadm_id, f.stay_id, f.hospital_id, f.site_region,
  f.gender, f.race, CAST(NULL AS STRING) AS insurance, CAST(NULL AS STRING) AS language,
  f.age, f.anchor_year_group, f.syndrome_label,
  vp.heart_rate,
  COALESCE(vp.sbp_art, va.sbp_nibp)                                   AS sbp,
  vp.resp_rate,
  vp.spo2,
  IF(COALESCE(vp.temp_c_vp, nc.temp_c_nc) BETWEEN 30 AND 43,
     COALESCE(vp.temp_c_vp, nc.temp_c_nc) * 9 / 5 + 32, NULL)         AS temp_f,
  l.* EXCEPT(stay_id),
  CASE WHEN l.b1_wbc IS NOT NULL AND l.b2_lactate IS NOT NULL
        AND l.b3_troponin_t IS NOT NULL AND l.b4_bicarbonate IS NOT NULL THEN 1 ELSE 0 END AS is_fully_observed
FROM filtered f
LEFT JOIN vp ON f.stay_id = vp.stay_id
LEFT JOIN va ON f.stay_id = va.stay_id
LEFT JOIN nc ON f.stay_id = nc.stay_id
LEFT JOIN labs l ON f.stay_id = l.stay_id
WHERE vp.heart_rate IS NOT NULL
ORDER BY f.site_region, f.hospital_id, f.stay_id;
