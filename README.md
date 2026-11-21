# Conformal Test Stewardship
### A self-calibrating differential-diagnosis engine on MIMIC-IV

**Clinical question.** At ICU admission, which acute syndrome is this —
*Sepsis/Shock · Acute cardiac · Respiratory failure · AKI · GI bleed · DKA · Acute neuro · PE · none of these (Other)* —
and which lab bundle is worth ordering to find out?

**Method.** Three layers, each addressing one failure mode of diagnostic AI:

| Layer | File | Addresses |
|---|---|---|
| Drop-masking DDx estimator | [`src/ddx_estimator.py`](src/ddx_estimator.py) | Informative missingness (“troponin was ordered ⇒ cardiac”) |
| Adaptive Conformal Inference | [`src/conformal_aci.py`](src/conformal_aci.py) | Over-confident single diagnoses → calibrated **set** with a $1-\alpha$ coverage guarantee, re-calibrated online under 2008→2019 shift |
| LinUCB stewardship bandit | [`src/bandit_stewardship.py`](src/bandit_stewardship.py) | Defensive over-testing → orders only bundles that shrink the set; penalised for *confident misses* |

**Data.** MIMIC-IV adult ICU stays via BigQuery (`physionet-data.mimiciv_hosp`, `mimiciv_icu`; credentialed access required).
Features = demographics + first-6h triage vitals (free) and four orderable first-24h bundles:
Chem/Heme (\$15) · Gas/Lactate (\$35) · Cardiac/Hepatic/Coag (\$65) · Metabolic/GI (\$90).

## Quickstart

```bash
pip install -r requirements.txt

# 1. In BigQuery, run sql/extract_mimiciv_cohort.sql and save the result as CSV:
#    data/mimiciv_cohort.csv   (≈20–30 MB; includes gender, anchor_year_group, is_fully_observed)

# 2. Policy comparison table
python run_experiment.py                      # uses data/mimiciv_cohort.csv
python run_experiment.py --data_path other.csv

# 3. Notebook + slide deck (same source file)
cd notebooks
jupyter nbconvert --to notebook --execute --inplace conformal_ddx_walkthrough.ipynb
jupyter nbconvert --to slides --no-input conformal_ddx_walkthrough.ipynb --output conformal_ddx_slides
```

If `data/mimiciv_cohort.csv` is absent, both the script and the notebook run on a MIMIC-shaped synthetic
stand-in so the pipeline can be verified end-to-end; the console says so explicitly.

## Design choices a reviewer will ask about
- **Train on all stays, evaluate on fully-observed stays.** Drop-masking lets the estimator learn from
  partially observed labs; bandit training and policy evaluation use only stays where all four bundles were
  drawn, so every counterfactual "order bundle *k*" has a real value behind it (no imputation).
- **Chronological split** on `anchor_year_group` → the test set is a genuine multi-year distribution shift.
- **Acute ICD sub-codes only** (e.g. DKA `E10.1/E11.1`, not all diabetes) + an open-world `Other` class.
- **Outcome-aware bandit reward**: terminal bonus if the true label is in the final set, doubled penalty
  for a *confident miss* (|C| = 1 and wrong).

## Key metrics
- `conformal_coverage` — must stay ≥ 0.90 for every policy (the guarantee).
- `confident_error_rate` — $P(|C|=1 \wedge Y\notin C)$: the retrospective proxy for **misdiagnosis**.
- `mean_ddx_set_size` vs `mean_cost_usd` — the stewardship Pareto frontier (λ sweep in the notebook).

## Alternative dataset
[`alt/synthea/`](alt/synthea/) contains a loader for MITRE's public Synthea 10k COVID-19 cohort — a
credential-free replication path with a different bundle schema. Not wired into the main pipeline.
