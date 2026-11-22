# When the Test Chooses the Test
### Conformal differential diagnosis and lab-test stewardship in the ICU: MIMIC-IV → eICU

UT Austin *AI in Healthcare*, High-Risk Project. Repository: https://github.com/viksabnis/ai_healthcare_hrp

**Question.** Can an ICU decision aid give a short list of possible diagnoses that contains the true one for ≥ 90 % of
patients, *and* order lab tests only when they shorten that list, without breaking the guarantee over time, at a
new hospital, or for any patient group?

Eight acute syndromes plus *Other*: sepsis/shock, acute cardiac, respiratory failure, AKI, GI bleed, DKA, acute
neurological event, pulmonary embolism. Four orderable lab bundles: Chem/Heme (\$15), Gas/Lactate (\$35),
Cardiac/Hepatic (\$65), Metabolic/GI (\$90).

## Headline findings (details in `paper/` and `results/`)
1. **The policy breaks its own guarantee.** Once the test-ordering policy chooses which tests to run, 90 % coverage drops
   to ~0.87. Recalibrating on patients processed the way the policy processes them restores it (0.896).
2. **A learned agent (LinUCB) doesn't beat a two-line rule** ("order the cheapest remaining test"). Exact bundle Shapley
   values show why: value per dollar falls in the same order as price.
3. **At a new hospital (eICU) the guarantee fails for every group.** About 100 group-balanced local labels restore it;
   labelling the most uncertain cases makes it worse.
4. **13 pre-registered predictions:** 8 held, 4 failed, 1 partly held. See [`PREREGISTRATION.md`](PREREGISTRATION.md)
   (committed before the experiments ran) and [`results/preregistration_outcomes.md`](results/preregistration_outcomes.md).

## Repository layout
| Path | Contents |
|---|---|
| `sql/` | BigQuery cohort extraction for MIMIC-IV v3.1 and eICU-CRD v2.0 |
| `src/ddx_estimator.py` | Drop-masking differential-diagnosis classifier (learns from partially observed labs) |
| `src/conformal_aci.py` | Split, Mondrian, policy-consistent and adaptive (ACI) conformal certificates |
| `src/bandit_stewardship.py` | LinUCB test-ordering agent and rule-based baselines |
| `src/fairness.py`, `src/transfer.py`, `src/stats.py` | Subgroup audits, MIMIC→eICU transfer, bootstrap / Clopper–Pearson |
| `src/xai.py` | Exact bundle Shapley, insertion curves, sanity checks, site-shift Shapley |
| `src/extensions.py` | Pre-registered experiments A (temporal recertification), D (IPW), M (low-resource menus) |
| `src/synth_loop.py` | Pre-registered experiment C (failure-driven synthetic-data loop, synthcity TVAE/CTGAN) |
| `src/pipeline.py`, `run_experiment.py` | End-to-end pipeline; writes every table in `results/` |
| `src/figures.py` | Paper figures → `results/figures/` |
| `results/` | **Aggregate** results only (CSV/JSON), figures, pre-registration outcomes |
| `paper/` | ACM `sigconf` LaTeX source (`main.tex`, `references.bib`) |
| `slides/` | Slide deck (`high_risk_project.pptx`, with speaker notes) and the script that builds it |
| `notebooks/` | BigQuery extraction notebook; earlier walkthrough notebook (covers the core pipeline only, not XAI or A/D/M/C) |

## Reproducing
Requires PhysioNet credentialed access to MIMIC-IV and eICU, linked to a Google Cloud project for BigQuery.

```bash
pip install -r requirements.txt

# 1. Run sql/extract_mimiciv_cohort.sql and sql/extract_eicu_cohort.sql in BigQuery
#    (or notebooks/00_extract_from_bigquery.ipynb) and save the results as
#    data/mimiciv_cohort.csv and data/eicu_cohort.csv  (data/ is git-ignored).

# 2. Main pipeline + experiments A, D, M  → results/*.csv, results/summary.json
python run_experiment.py --seeds 5

# 3. Figures
python -m src.figures

# 4. Experiment C (needs Python 3.11 + synthcity; opacus pinned for torch compatibility)
pip install synthcity opacus==1.5.2
TQDM_DISABLE=1 python -m src.synth_loop

# 5. Slides
pip install python-pptx && python slides/build_slides.py
```

## Data governance
- **No patient-level data is in this repository.** `data/`, `models/`, `synthetic/` and synthcity's `workspace/` cache
  are git-ignored. `results/` holds only aggregate statistics (no reported cell has fewer than 11 patients; the smallest is 17); the illustrative
  patient in the paper is a feature-wise median across 361 patients.
- Synthetic records and trained models derived from MIMIC-IV/eICU are generated in memory and never saved or released,
  in line with the PhysioNet Credentialed Health Data Use Agreement.
- No large language model is used in the method. An AI coding assistant was used for software development.

## Citation of data
Johnson et al., *MIMIC-IV, a freely accessible electronic health record dataset*, Scientific Data 10 (2023).
Pollard et al., *The eICU Collaborative Research Database*, Scientific Data 5 (2018).
