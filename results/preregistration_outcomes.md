# Pre-registration outcomes

Predictions committed in `PREREGISTRATION.md` (git commit `6609e84`, 2026-11-21 06:52:58 UTC, before any of these experiments ran).
✅ confirmed · ❌ falsified · ◐ partially confirmed

## A — Periodic recertification over time

| ID | Prediction | Result | Verdict |
|---|---|---|:-:|
| A1 | Static certificate under-covers in ≥1 later period | 2014–16: 0.874 [0.854, 0.892]; 2017–19: **0.829** [0.805, 0.852]; 2020–22: 0.846 [0.816, 0.872] | ✅ |
| A2 | Rolling recalibration (previous period's labels) is within target in **every** later period | 2017–19: **0.859** [0.836, 0.879] — fails; other periods within target | ❌ |
| A3 | Recalibrate + retrain keeps coverage **and** gives smaller sets than recalibration alone in the last two periods | Sets smaller (3.30 vs 3.77; 4.08 vs 4.51) but coverage fails in 2014–16 (0.878) and 2017–19 (0.857) | ❌ |
| A4 | Online ACI holds ~0.90 but with larger sets than rolling recalibration | Coverage 0.898–0.900 in **every** period; sets larger in 3 of 4 periods (4.73 vs 3.77 in 2017–19), smaller in 2020–22 | ◐ |

**What it means:** relearning *once per period* lags drift. Only per-patient label feedback (online ACI) kept the guarantee in every period, and it did so by widening sets exactly when the drift was worst (2017–19). Retraining sharpens predictions but doesn't by itself restore coverage. None of the marginal methods protects the worst group: in 2020–22 worst-group coverage ranges from 0.745 (static) to 0.83.

## D — IPW beyond the fully-observed subset

Propensity AUC 0.71; effective sample size 656 of 1,473; max weight 7.2.

| ID | Prediction | Result | Verdict |
|---|---|---|:-:|
| D1 | LinUCB weighted coverage within 2 pts of unweighted | 0.902 vs 0.896 (Δ 0.005) | ✅ |
| D2 | LinUCB cost < ½ of all-bundles after weighting | \$92.8 vs \$205 (ratio 0.45); note cost rises from \$71.6 under weighting | ✅ |
| D3 | Weighting does not recover the all-stays label mix: Sepsis share stays > 5 pts above | Sepsis 0.322 (IPW) vs 0.237 (all stays); Acute_Neuro 0.115 vs 0.228 | ✅ |

**What it means:** the main conclusions survive reweighting to the full cohort, but the selection into full work-ups depends on severity that the observed covariates don't capture. This limitation can't be removed with this data and must be stated.

## M — Low-resource test menus

| ID | Prediction | Result | Verdict |
|---|---|---|:-:|
| M1 | Recalibrated per menu, coverage within target for **every** menu | Full menu 0.874 [0.856, 0.891] and no-troponin 0.883 [0.865, 0.899] fall short; sparse menus are within target | ❌ |
| M2 | Chem/Heme-only gives mean set size ≥ 4.5 of 9 | 4.69 | ✅ |
| M3 | Removing Cardiac/Hepatic widens sets most for Acute_Cardiac/PE patients | Combined Cardiac+PE +1.48 (Acute_Cardiac +1.64 alone) vs ≤ 0.77 for any other syndrome; note PE alone (+0.58, n=66) widened slightly less than GI_Bleed (+0.61, n=46) among syndromes with n ≥ 30, and less than smaller AKI (+0.72, n=25) and DKA (+0.76, n=17) groups | ✅ |

**What it means:** richer menus give sharper sets, but they're *more* fragile to temporal shift. That's the same mechanism as the headline result: the more confident the state, the more the certificate under-covers when the world moves. For low-resource settings, **troponin is the test you can't drop** (top-1 0.557 → 0.430). The blood-gas bundle is dispensable when the others are available (top-3 0.818 without it vs 0.808 with it). A \$50 point-of-care menu keeps top-3 at 0.739.

## C — Synthesis loop

Setup: each round finds the two worst (race × sex × age) slices on real validation split A and adds training cases there: twice as many as the real fully-observed cases in each slice, always generated from the original real rows. It then retrains, recalibrates on **real** split B and is judged on the held-out real test set, always on the round-0 target slices. Arms: no augmentation, oversampling of real slice cases, TVAE and CTGAN (synthcity), 3 rounds × 3 seeds. Targets were mostly `Other/Unknown|F|<65` and `White|M|65+`. Generators were trained and used in memory; no synthetic records or models were saved.

Target-slice results on test (mean over 3 seeds; seed SD in parentheses):

| Arm | Round 1 set size | Round 2 | Round 3 | Target-slice coverage (R1–R3) |
|---|---|---|---|---|
| None (baseline) | 3.59 (0.06) | — | — | 0.895 |
| Oversample real | 3.62 (0.19) | 3.69 (0.15) | 3.61 (0.16) | 0.880–0.882 |
| TVAE | 3.77 (0.14) | 3.74 (0.21) | 3.80 (0.19) | 0.887–0.890 |
| CTGAN | 3.74 (0.08) | 3.89 (0.05) | 3.72 (0.17) | 0.876–0.893 |

| ID | Prediction | Result | Verdict |
|---|---|---|:-:|
| C1 | Synthetic augmentation does not beat real oversampling on worst-slice set size at matched coverage | Synthetic sets are *larger* (3.72–3.89 vs 3.61–3.69) at similar coverage; no augmentation arm beats the no-augmentation baseline (3.59) | ✅ |
| C2 | Rounds 2–3 are no better than round 1 | Best later-round gain is 0.02–0.03 of a diagnosis, well inside the seed SD (0.14–0.21) | ✅ |
| C3 | Calibrating on synthetic cases breaks the guarantee on real patients (real coverage CI excludes 0.90) | Opposite direction: TVAE 0.907 (seed CIs [0.880, 0.912], [0.906, 0.934], [0.886, 0.917]); CTGAN 0.944 (all CIs above 0.90, e.g. [0.920, 0.946]). Lists grow from ~3.6 to 4.17 (TVAE) and 5.11 (CTGAN) | ❌ |

**What it means:** synthetic patients never beat simply re-using the real ones, and repeating the loop did not help. Calibrating on synthetic patients didn't make the certificate unsafe; it made it **uninformative**. The generators produce cases that look harder than real ones (note also that `syndrome_label` was passed as an integer code rather than categorical, and demographic raking was re-applied after augmentation), so the threshold is set too loose, coverage overshoots (CTGAN 0.94) and lists get 16–43% longer. C3 is recorded as falsified because the stated failure (under-coverage) did not happen, but the certificate is still miscalibrated: CTGAN's intervals exclude 0.90 from above.

## Tally

13 pre-registered predictions: **8 confirmed, 4 falsified (A2, A3, M1, C3), 1 partial (A4).**
