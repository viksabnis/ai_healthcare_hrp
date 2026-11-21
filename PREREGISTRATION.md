# Pre-registered predictions

Written **before** running experiments A, D, M and C. Each hypothesis states the expected direction and a
falsification criterion. Results are reported against these, hits and misses alike, in `results/preregistration_outcomes.md`.

Conventions: coverage target 1 − α = 0.90; "within target" means the 95 % Clopper–Pearson CI includes 0.90;
groups with n < 30 are not used for claims; all numbers are computed on real held-out patients.

---

## A — Periodic recertification over time (MIMIC-IV year groups 2008 → 2022)

Setup: estimator trained on 2008–10; certificate for the full-bundle predictor. Each later year group is a deployment period.

| ID | Prediction | Falsified if |
|---|---|---|
| A1 | A **static** certificate (calibrated once in 2008–10) under-covers in later periods: coverage CI excludes 0.90 in at least one of 2014–16, 2017–19, 2020–22 | All later periods have CI including 0.90 |
| A2 | **Rolling recalibration** on the previous period's labelled patients restores coverage: CI includes 0.90 in every later period | Any later period's CI excludes 0.90 |
| A3 | **Recalibration + periodic retraining** keeps coverage (as A2) **and** gives smaller mean sets than recalibration alone in the last two periods | Sets are not smaller, or coverage fails |
| A4 | **Online ACI** holds aggregate coverage near 0.90 but with **larger** sets than rolling recalibration | ACI sets are not larger |

## D — Inverse-probability weighting beyond the fully-observed subset

Setup: weight each fully-observed test patient by 1 / P(fully observed | demographics, vitals, year group).

| ID | Prediction | Falsified if |
|---|---|---|
| D1 | Weighted coverage of the policy-consistent certificate stays within 2 points of the unweighted value for LinUCB | Difference > 0.02 |
| D2 | LinUCB still costs less than half of all-bundles after weighting | Weighted cost ratio ≥ 0.5 |
| D3 | Weighting on observed covariates does **not** fully recover the all-stays label mix (selection depends on unobserved severity): weighted share of Sepsis remains > 5 points above the all-stays share | Weighted Sepsis share within 5 points of the all-stays share |

## M — Low-resource test menus (Lancet Commission framing)

Setup: certificate recalibrated per menu on split B; evaluate the "order everything available" state on test.

| ID | Prediction | Falsified if |
|---|---|---|
| M1 | Recalibrated per menu, coverage stays within target for **every** menu | Any menu's CI excludes 0.90 |
| M2 | A **Chem/Heme-only** menu yields a clinically marginal differential: mean set size ≥ 4.5 of 9 | Mean set size < 4.5 |
| M3 | Removing **Cardiac/Hepatic** widens sets most for patients whose true syndrome is Acute_Cardiac or Pulmonary_Embolism (larger increase than for any other syndrome group) | Another syndrome group has a larger increase |

## C — Failure-driven synthesis loop with a real-data referee

Setup: identify worst slices on a real validation split, synthesize training cases there, retrain, recalibrate on real data, judge on held-out real data; baseline = oversampling the real slice cases.

| ID | Prediction | Falsified if |
|---|---|---|
| C1 | Synthetic augmentation does **not** beat real oversampling on worst-slice set size at matched (within-target) coverage | Synthetic gives a smaller worst-slice set size than oversampling, by more than its seed spread |
| C2 | Iterating the loop does not help after the first round: round-2/3 worst-slice set size is no better than round 1 | A later round is better than round 1 by more than its seed spread |
| C3 | Calibrating the certificate on **synthetic** cases breaks the guarantee on real patients: real coverage CI excludes 0.90 | Real coverage CI includes 0.90 |
