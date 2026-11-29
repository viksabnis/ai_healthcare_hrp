# Video script: "When the Test Chooses the Test"

**Target length:** about 9 minutes (≈ 1,142 spoken words). The limit is 5–10 min.
**Pace:** timings assume about 125 words a minute, the pace measured from the 11-minute recording (pauses included). Even at the slowest pace in that recording (about 115 words a minute) this script stays under 10 minutes.
**How to use:** read the plain text aloud. *[Bracketed italics]* are cues, not spoken: **[CLICK]** means advance the slide, and *[point]* means move the cursor to that part of the slide. **Bold** marks words to stress.
**Voice:** the narration presents the work from the system's perspective ("the system…", "the study…"), matching the paper. Only the opening line names the author.
The same text is in the PowerPoint speaker notes, so Presenter View shows it while you record.

Pronunciation: *conformal* = con-FOR-mal · *Shapley* = SHAP-lee · *eICU* = "e-I-C-U" · *MIMIC* = "mimic".

---

## Slide 1: Title (0:00–0:26)

Hello. This is "When the Test Chooses the Test," a high-risk project for AI in Healthcare by Vikram Sabnis.

Can an AI system give ICU clinicians a short list of diagnoses that is **guaranteed** to contain the right one, and does that guarantee survive real hospital conditions? Without adaptation, **no**. How it breaks—and what fixes it—is the main result.

*[CLICK]*

## Slide 2: Why it matters (0:26–1:11)

Diagnostic error kills or permanently disables about **795,000** Americans every year. Four of the top five conditions behind that harm, stroke, sepsis, pneumonia and blood clots, are acute presentations seen in the ICU.

The opposite failure is ordering every test "just in case," which adds cost, blood draws and delay. And almost **half** the world has little or no access to diagnostic tests.

The system treats these as one problem: **uncalibrated uncertainty**. Without knowing how wide the list of possible diagnoses should be, there is no principled point at which to stop testing.

*[CLICK]*

## Slide 3: The idea (1:11–2:04)

Here's the system. *[point to the "Diagnostic model" box]* A boosted-tree model predicts which of eight acute syndromes, or "Other," a patient has, from vital signs plus whatever lab bundles have been ordered. It is trained with lab results randomly hidden, so it works at every stage of a work-up.

*[point to the "Guarantee check" box and the list below it]* Conformal prediction turns its probabilities into a list that contains the true diagnosis for at least **90 percent** of patients.

*[point to the diamond and the orange box]* A policy then decides whether to order the next bundle, at fifteen to ninety dollars, or to stop: either a learned agent or a simple rule.

The catch: the guarantee only holds if new patients **resemble** the ones it was calibrated on. This project tests that catch.

*[CLICK]*

## Slide 4: Data and method (2:04–2:40)

The data is real: **33,674** ICU admissions from MIMIC-IV in Boston, and **66,754** patients from eICU, a network of US hospitals whose diagnoses the model never learned from. Only aggregate results are reported.

Splits are chronological, so testing happens on later years, and every coverage number has an exact confidence interval.

After the initial exploratory findings, **thirteen predictions** were committed to a timestamped git record before the follow-up experiments ran, so anyone can check which bets were won and lost.

*[CLICK]*

## Slide 5: Finding 1, the policy breaks its own guarantee (2:40–3:33)

Finding one: **the policy breaks its own guarantee.**

*[point to the first blue bar]* Where it was calibrated, coverage is 0.90, so the promise holds. *[point to the second blue bar]* In later years, *[point to the orange bars]* or when the agent chooses where to stop testing, it drops to 0.88, and with both together to 0.87, with a confidence interval that excludes 0.90.

Why? The guarantee was calibrated on one kind of patient state, and the agent stops in **different** states: the ones where it already feels confident.

*[point to the green bar]* The fix: re-check the cutoff on patients processed the way the agent processes them. Coverage returns to **0.896**.

The lesson: a guarantee belongs to the states it was calibrated on, and an adaptive testing policy changes those states.

*[CLICK]*

## Slide 6: Finding 2, a two-line rule matches the learned agent (3:33–4:07)

Finding two: **a two-line rule matches the learned agent.**

The agent saves **133 dollars** per patient compared with ordering everything, but loses eight points of top-1 accuracy, and its cost swings from 35 to 161 dollars across random seeds.

*[point to the frontier]* A simple rule, "order the cheapest remaining bundle," sits on the cost–accuracy frontier and matches or exceeds most agent settings.

Why does a simple rule do so well? The explanations answer that.

*[CLICK]*

## Slide 7: Explanations, tested (4:07–5:00)

For each patient, the system computes exact Shapley values: how many diagnoses each test bundle **removed** from the list.

*[point to the left panel]* Per hundred dollars, the cheapest bundle removes almost four diagnoses, and under these representative prices, value per dollar falls in the same order that price rises—which is why cheapest-first works so well.

*[point to the three lines at the bottom]* The explanations pass the course's three checks. **Faithful to the data:** *[point to the right panel]* revealing tests in Shapley order raises the probability of the true diagnosis fastest. **Faithful to the model:** the values add up exactly, and they change when the model is retrained on shuffled labels. **Useful:** the top-ranked bundle corrects the diagnosis 25 percent of the time, versus 14 percent for a random one.

*[CLICK]*

## Slide 8: Finding 3, a new hospital breaks it for White and Black patients (5:00–5:57)

Finding three: **a new hospital breaks the guarantee for White and Black patients.**

At eICU, coverage falls below 90 percent for White patients, at 0.855, and Black patients, at 0.817.

Is that because the patients differ? Mostly, no. Reweighting MIMIC to match eICU on every measured variable would slightly **raise** coverage. The drop points instead to how diagnoses are coded and how tests like troponin are used.

*[point to the curves]* What fixes it? About **100 local labels**, sampled evenly across patient groups, bring the worst group back to about 0.90, at the cost of wider lists. Labelling the most uncertain cases, a common instinct, is worse than no local labels at all, because it gives the calibration a biased sample.

*[CLICK]*

## Slide 9: Pre-registered bets (5:57–6:53)

Thirteen predictions were committed before the experiments ran. **Eight held, four failed, one partly held.**

Over time, a guarantee set once failed from 2014 onward, as predicted. The prediction that recalibrating or retraining once per period would fix it was **wrong**. Only patient-by-patient recalibration held 90 percent in every period, by widening the lists when drift was worst.

Reweighting to all patients left the conclusions intact, and in low-resource test menus troponin is the test that can't be dropped.

On synthetic data, generated patients never beat duplicating real ones. Calibrating on them was predicted to break the guarantee. Instead it **overshot**, to 91 to 94 percent, with lists up to 43 percent longer: not unsafe, but not useful.

*[CLICK]*

## Slide 10: Is it the model or the data? (6:53–7:51)

Top-1 accuracy of about 56 percent can sound low. *[point to the left panel]* But eight models across six families, including the perceptron and other online learners, did no better than boosted trees.

So the limit is the **data**. *[point to the right panel]* Richer bedside, history and lab inputs made the lists 17 to 26 percent shorter, but coverage at the new hospital fell from 0.85 to as low as 0.76, because those inputs are recorded differently there.

*[point to the "Labels" line]* Diagnosis definitions matter too: on the 65 percent of eICU stays with an ICD code, eICU's two label sources agree on 62 percent of patients. Relabelling with MIMIC's codes lifts base coverage from 0.86 to 0.89 there—partly by shifting cases to "Other"—while richer inputs stay near 0.82 to 0.83. Better data makes local re-checking matter more, not less.

*[CLICK]*

## Slide 11: Ethics and takeaway (7:51–8:58)

Three ethical points.

First: **audit by race, don't decide by race.** Race is excluded from inputs, and a race-specific cutoff didn't help Black patients; age and sex are audited too, and on base inputs every MIMIC group interval includes 0.90.

Second: **equal error is not equal burden.** An equity rule sent Black patients for every test, at 205 dollars versus 85 without it, with no measurable benefit. Extra blood draws and delay are harm, not just cost.

Third: **a self-recalibrating tool is a moving device.** Updates can be pre-specified under FDA guidance, and label-free monitors detected a new hospital only late or unreliably.

*[point to the blue sentence]* The takeaway: **a guarantee is only as valid as the match between where it was calibrated and where it's used.**

The next step is to measure real missed diagnoses. The code and paper are on GitHub. Thank you.

---

## Recording checklist
- [ ] Open the PPTX, go to **Slide Show → Presenter View**, and record with Panopto, Zoom or PowerPoint's *Record*.
- [ ] Glance at the time when you reach slide 6 (it should be near 3:33) and slide 10 (near 6:53). If you are more than 30 seconds behind, skip the second paragraph on slide 9.
- [ ] Keep mid-slide pauses short, and trim any silence at the start and end of the recording.
- [ ] Upload to Panopto and name the video **Sabnis_V** (last name and first initial), as the assignment requires.
- [ ] Paste the Panopto link into line 29 of `main.tex` in Overleaf.
