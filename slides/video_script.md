# Video script: "When the Test Chooses the Test"

**Target length:** about 9½ minutes (≈ 1,430 words at a relaxed 150 words/min). The limit is 5–10 min.
**How to use:** read the plain text aloud. *[Bracketed italics]* are cues, not spoken: **[CLICK]** means advance the slide, and *[point]* means move the cursor to that part of the slide. **Bold** marks words to stress.
**Voice:** the narration presents the work from the system's perspective ("the system…", "the study…"), matching the paper. Only the opening line names the author.
The same text is in the PowerPoint speaker notes, so Presenter View shows it while you record.

Pronunciation: *conformal* = con-FOR-mal · *Shapley* = SHAP-lee · *LinUCB* = "lin-U-C-B" · *eICU* = "e-I-C-U" · *MIMIC* = "mimic".

---

## Slide 1: Title (0:00–0:25)

Hello. This is "When the Test Chooses the Test," a high-risk project for AI in Healthcare by [Your Name].

The question is simple. Can an AI system give ICU clinicians a short list of possible diagnoses that is **guaranteed** to contain the right one? And does that guarantee survive real hospital conditions? The short answer: mostly, **no**. And the ways it breaks turned out to be the most useful result.

*[CLICK]*

## Slide 2: Why it matters (0:25–1:15)

Why does this matter? A 2024 study from Johns Hopkins estimates that about **795,000** Americans die or are permanently disabled by diagnostic error every year. Four of the top five conditions behind that harm are stroke, sepsis, pneumonia and blood clots, which are exactly the acute presentations seen in the ICU.

There's an opposite failure too: ordering every test "just in case." That costs money, means more blood draws, and delays care. And globally, the Lancet Commission found that almost **half** the world has little or no access to diagnostic tests at all.

The system treats these as one problem: **uncalibrated uncertainty**. Without knowing how wide the list of possible diagnoses should be, there is no principled point at which to stop testing.

*[CLICK]*

## Slide 3: The idea (1:15–2:05)

Here's the system. *[point to the "Estimator" box]* A boosted-tree model predicts which of eight acute syndromes, or "Other," a patient has, using vital signs plus whatever lab bundles have been ordered. It is trained with lab results randomly hidden, so it works at every stage of a work-up.

*[point to the "Certificate" and "Differential set" boxes]* Next, conformal prediction turns its probabilities into a list (say sepsis, cardiac, or pulmonary embolism) with a guarantee: the true diagnosis is on the list for at least **90 percent** of patients.

*[point to the diamond and the orange box]* Then a policy decides whether to order the next bundle, which costs fifteen to ninety dollars, or to stop. The study compares a learned agent, a contextual bandit called LinUCB, against simple rules.

The guarantee has one catch: it only holds if new patients **resemble** the ones it was calibrated on. This whole project is about testing that catch.

*[CLICK]*

## Slide 4: Data and method (2:05–2:45)

The data is real. MIMIC-IV provides **33,674** adult ICU admissions from Boston, from 2008 to 2022. eICU, from more than 200 US hospitals, provides **66,754** patients whose diagnoses the model never learned from. Both were accessed through BigQuery under a PhysioNet credential, and only aggregate results are reported.

Splits are chronological, so testing happens on later years. Every coverage number has an exact confidence interval, and settings were chosen on a separate split.

Most importantly, before the final experiments, **thirteen predictions** were committed to a timestamped git record, so anyone can check which bets were won and which were lost.

*[CLICK]*

## Slide 5: Finding 1, the policy breaks its own guarantee (2:45–3:40)

Finding one is the headline: **the policy breaks its own guarantee.**

*[point to the first blue bar]* On patients from the calibration period, stopped at random points in their work-up, coverage is 0.90, so the promise holds. *[second blue bar]* Move to later years and it drops to 0.88. *[first orange bar]* Keep the same years but let the agent choose where to stop testing, and it's also 0.88. *[second orange bar]* Both together give 0.87, and the confidence interval excludes 0.90. *[grey bar]* Using a separate cutoff for each stage of the work-up doesn't fix it.

Why? The guarantee was calibrated on one kind of patient state, and the agent stops in **different** states: the ones where it already feels confident.

*[point to the green bar]* The fix is simple: re-check the cutoff on patients processed the way the agent processes them. That brings coverage back to **0.896**.

The lesson: a conformal guarantee belongs to the states it was calibrated on, and any adaptive testing policy changes those states.

*[CLICK]*

## Slide 6: Finding 2, a two-line rule beats the learned agent (3:40–4:25)

Finding two: **a two-line rule beats the learned agent.**

The agent saves **133 dollars** per patient compared with ordering everything. But it loses eight points of top-1 accuracy and six points of top-3, and both confidence intervals exclude zero. It's also unstable: across five random seeds, its average cost ranges from 35 to 161 dollars.

*[point to the frontier]* Meanwhile, a simple rule, "order the cheapest remaining bundle, at most two," sits on the cost–accuracy frontier and matches or beats most agent settings.

So why would a simple rule win? The explanations answer that.

*[CLICK]*

## Slide 7: Explanations, tested (4:25–5:20)

For each patient, the system computes exact Shapley values: how many diagnoses each test bundle **removed** from the list. With only four bundles there are just sixteen combinations, so no approximation is needed.

*[point to the left panel]* Per hundred dollars, the cheap chemistry-and-hematology bundle removes almost four diagnoses, and value per dollar falls in exactly the order that price rises. So the best order really **is** cheapest-first. A policy built only from the explanations turns out to be identical to that rule.

*[point to the three lines at the bottom]* The explanations are checked against the course's three criteria. **Faithful to the data:** *[point to the right panel]* ordering tests in Shapley order raises the probability of the true diagnosis faster than random or reverse order. **Faithful to the model:** the values add up exactly, and per-patient rankings change almost completely when the model is retrained on shuffled labels. **Useful:** the top-ranked bundle corrects the diagnosis 25 percent of the time, versus 14 percent for a random one.

*[CLICK]*

## Slide 8: Finding 3, a new hospital breaks it for everyone (5:20–6:15)

Finding three: **a new hospital breaks the guarantee for everyone.**

At eICU, coverage falls below 90 percent for both White patients, at 0.855, and Black patients, at 0.817.

Is that because eICU patients look different? Mostly, no. Reweighting MIMIC to match eICU on every measured variable would actually **raise** coverage slightly. Most of the drop is unexplained by the data, which points to differences in how diagnoses are coded and how tests like troponin are used. The cardiac bundle removes only half as many diagnoses at eICU.

*[point to the curves]* What fixes it? About **100 local labels**, sampled evenly across patient groups, bring the worst group back to about 0.90. What makes it worse is labelling the most uncertain cases, a common active-learning instinct. It ends up below having no local labels at all, because it hands the calibration a biased sample.

*[CLICK]*

## Slide 9: Pre-registered bets (6:15–7:15)

Now the bets: thirteen predictions, committed before the experiments ran. **Eight held, four failed, one partly held.**

Over time: a guarantee set once failed from 2014 onward, as predicted. The study also predicted that recalibrating, or even retraining, once per period would fix it. **Wrong.** Both still failed in 2017 to 2019. Only online, patient-by-patient recalibration held 90 percent in every period, by widening the lists when drift was worst.

Reweighting to all patients, not just the 18 percent with complete labs, left the conclusions intact. And in low-resource test menus, troponin is the test that can't be dropped: without it, top-1 accuracy falls from 56 to 43 percent.

Finally, synthetic data. Generated patients never beat simply duplicating real ones, and repeating the loop didn't help. The prediction was that calibrating on synthetic patients would break the guarantee. Instead it **overshot**, to 91 to 94 percent, with lists up to 40 percent longer. That's not unsafe, but it's no longer useful.

*[CLICK]*

## Slide 10: Is it the model or the data? (7:15–8:20)

Top-1 accuracy of around 56 percent can sound low, so the study checked whether a different learner would help. *[point to the left panel]* Eight model families were tried on the same inputs, including the perceptron and other online learners. None beat boosted trees, and ten times more training data added less than three points. Newer online conformal methods shortened the lists by at most five percent.

So the limit is the **data**. *[point to the right panel]* Adding bedside information, prior history and wider lab panels made the lists 17 to 26 percent shorter. But coverage at the new hospital fell from 0.85 to 0.81, and to 0.76 with ICU type, because these inputs are recorded differently there. Better data made the guarantee **less** portable. Choosing inputs that are recorded the same way at both hospitals won back only part of it. And the main reason is the labels: eICU's two diagnosis sources agree on only 62 percent of patients, and when eICU is relabelled with the same codes as MIMIC, coverage rises to 0.89. Local re-checking matters more, not less.

*[CLICK]*

## Slide 11: Ethics and takeaway (8:20–9:20)

Three ethical points.

First: **audit by race, but don't decide by race.** The model doesn't use race as an input. Race is used only to check coverage, and a race-specific cutoff didn't help Black patients.

Second: **equal error is not equal burden.** An equity rule that tried to equalize miss rates sent Black patients for every test, at 205 dollars versus 85, with no measurable benefit. Extra blood draws and delay are a harm, not just a cost.

Third: **a self-recalibrating tool is a moving medical device.** The FDA expects those updates to be planned in advance, and label-free drift monitors weren't enough to notice a new hospital.

*[point to the blue sentence]* So the one-sentence takeaway: **a guarantee is only as valid as the match between where it was calibrated and where it's used.**

The next step is to measure real missed diagnoses and compare the system against real clinician ordering in the MC-MED emergency dataset. The code and paper are on GitHub. Thank you.

---

## Recording checklist
- [ ] Replace **[Your Name]** above and **[Author Name]** on slide 1.
- [ ] Open the PPTX, go to **Slide Show → Presenter View**, and record with Panopto, Zoom or PowerPoint's *Record* (*Record → From Beginning* also captures your slide timings).
- [ ] Do one practice read with a timer. If you run over 9½ minutes, cut the second paragraph on slides 2 and 9 first; they are the easiest to drop.
- [ ] Upload to Panopto and name the video **Lastname_F** (last name and first initial), as the assignment requires.
- [ ] Paste the Panopto link into line 29 of `main.tex` in Overleaf.
