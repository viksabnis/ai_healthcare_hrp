-- BigQuery SQL: ICD-harmonized labels for the eICU cohort (exploratory follow-up to experiment B).
-- The main eICU labels come from the APACHE admission diagnosis (a free-text admission category), whereas MIMIC
-- labels come from the primary DISCHARGE billing code. Here eICU is relabelled from its own ICD codes, using the
-- PRIMARY diagnosis entry (preferring the one active at unit discharge, then the latest), mapped with exactly the
-- same ICD-9/ICD-10 prefix groups as extract_mimiciv_cohort.sql. Same cohort (CTEs copied verbatim); joined on stay_id.

WITH base AS (
  SELECT
    p.patientunitstayid AS stay_id,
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
dx AS (
  SELECT d.patientunitstayid AS stay_id, d.icd9code,
         ROW_NUMBER() OVER (PARTITION BY d.patientunitstayid
                            ORDER BY IF(LOWER(CAST(d.activeupondischarge AS STRING)) = 'true', 1, 0) DESC,
                                     d.diagnosisoffset DESC, d.diagnosisid DESC) AS rn
  FROM `physionet-data.eicu_crd.diagnosis` d
  JOIN filtered f ON d.patientunitstayid = f.stay_id
  WHERE d.diagnosispriority = 'Primary' AND d.icd9code IS NOT NULL AND TRIM(d.icd9code) != ''
),
codes AS (
  SELECT stay_id, REPLACE(TRIM(code), '.', '') AS c
  FROM dx, UNNEST(SPLIT(icd9code, ',')) AS code
  WHERE rn = 1
),
flags AS (
  SELECT stay_id,
    MAX(IF(SUBSTR(c,1,3) IN ('A40','A41','038') OR SUBSTR(c,1,4) IN ('R652','9959'), 1, 0)) AS f_sepsis,
    MAX(IF(SUBSTR(c,1,3) IN ('I21','I20','410') OR SUBSTR(c,1,5) IN ('I5021','I5023','I5031','I5033'), 1, 0)) AS f_cardiac,
    MAX(IF(SUBSTR(c,1,3) IN ('J96','J18','518','486') OR SUBSTR(c,1,4) IN ('J441','4912'), 1, 0)) AS f_resp,
    MAX(IF(SUBSTR(c,1,3) IN ('N17','584'), 1, 0)) AS f_aki,
    MAX(IF(SUBSTR(c,1,3) IN ('K92','578') OR SUBSTR(c,1,4) IN ('K250','K254','K260','K264'), 1, 0)) AS f_gib,
    MAX(IF(SUBSTR(c,1,4) IN ('E101','E111','E131','2501'), 1, 0)) AS f_dka,
    MAX(IF(SUBSTR(c,1,3) IN ('I63','I61','I60','434','431'), 1, 0)) AS f_neuro,
    MAX(IF(SUBSTR(c,1,3) IN ('I26','415'), 1, 0)) AS f_pe
  FROM codes GROUP BY stay_id
)
SELECT f.stay_id,
  CASE
    WHEN fl.stay_id IS NULL THEN NULL
    WHEN fl.f_sepsis = 1 THEN 'Sepsis_Shock'
    WHEN fl.f_cardiac = 1 THEN 'Acute_Cardiac'
    WHEN fl.f_resp = 1 THEN 'Resp_Failure'
    WHEN fl.f_aki = 1 THEN 'Acute_Kidney_Injury'
    WHEN fl.f_gib = 1 THEN 'GI_Bleed'
    WHEN fl.f_dka = 1 THEN 'DKA_Metabolic'
    WHEN fl.f_neuro = 1 THEN 'Acute_Neuro'
    WHEN fl.f_pe = 1 THEN 'Pulmonary_Embolism'
    ELSE 'Other'
  END AS syndrome_label_icd
FROM filtered f
LEFT JOIN flags fl ON f.stay_id = fl.stay_id;
