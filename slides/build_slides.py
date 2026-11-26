"""
Builds slides/high_risk_project.pptx (16:9) from the aggregate figures in results/figures, with speaker notes
timed for an ~8-minute recording. Opens in PowerPoint, Keynote, or Google Slides (File > Import slides).

    python slides/build_slides.py
"""
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "results", "figures")
OUT = os.path.join(ROOT, "slides", "high_risk_project.pptx")

INK, ACCENT, MUTED = RGBColor(0x1F, 0x29, 0x37), RGBColor(0x2F, 0x6F, 0xA6), RGBColor(0x6B, 0x72, 0x80)
GREEN, RED = RGBColor(0x3B, 0x8A, 0x4F), RGBColor(0xB8, 0x42, 0x3A)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, runs, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, line in enumerate(runs if isinstance(runs, list) else [runs]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if isinstance(line, tuple) and len(line) == 2 and isinstance(line[0], str) and isinstance(line[1], dict):
            line = (line,)
        if isinstance(line, tuple):
            for seg, kw in line:
                r = p.add_run(); r.text = seg
                r.font.size = Pt(kw.get("size", size)); r.font.bold = kw.get("bold", bold)
                r.font.color.rgb = kw.get("color", color)
        else:
            r = p.add_run(); r.text = line
            r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
        p.space_after = Pt(8)
    return tb


def slide(title, notes, kicker=None):
    s = prs.slides.add_slide(BLANK)
    if kicker:
        text(s, 0.6, 0.35, 12, 0.4, kicker, size=14, color=ACCENT, bold=True)
    text(s, 0.6, 0.65, 12.2, 0.9, title, size=30, bold=True)
    s.notes_slide.notes_text_frame.text = notes.strip()
    return s


def img(s, name, x, y, w=None, h=None):
    path = os.path.join(FIG, name)
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    s.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def bullets(s, items, x=0.6, y=1.7, w=5.6, size=19):
    text(s, x, y, w, 5.2, [f"•  {t}" if isinstance(t, str) else t for t in items], size=size)


synth = None
p = os.path.join(ROOT, "results", "synthesis_summary.json")
if os.path.exists(p):
    synth = json.load(open(p))

# 1 ---------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
text(s, 0.8, 2.0, 11.8, 1.2, "When the Test Chooses the Test", size=44, bold=True)
text(s, 0.8, 3.1, 11.8, 0.8, "Conformal differential diagnosis under adaptive testing, drift, and site shift", size=24, color=ACCENT)
text(s, 0.8, 4.4, 11.8, 1.2, ["[Author Name]  ·  AI in Healthcare — High-Risk Project", "MIMIC-IV (33,674 ICU admissions) · eICU (66,754 patients)"], size=18, color=MUTED)
s.notes_slide.notes_text_frame.text = (
    "Hi, I'm [name]. My high-risk project asks whether an AI system can give ICU clinicians a differential diagnosis "
    "that is guaranteed to contain the right answer — and whether that guarantee survives real clinical conditions. "
    "Spoiler: it mostly doesn't, and the ways it breaks are the interesting part.")  # ~0:20

# 2 ---------------------------------------------------------------- why
s = slide("Misdiagnosis and over-testing are the same failure", kicker="WHY IT MATTERS", notes="""
Diagnostic error seriously harms about 795,000 Americans every year, according to Johns Hopkins. Most of that harm comes
from a few acute conditions — stroke, sepsis, pneumonia, blood clots — exactly what we see in the ICU. The opposite
failure is ordering every test just in case, which costs money and harms patients too. And globally, nearly half the
world has little access to diagnostic testing at all. My view is that all of these are failures of calibrated
uncertainty: if you don't know how wide your differential should be, you can't know when to stop testing.""")
bullets(s, [
    "≈ 795,000 Americans die or are permanently disabled by diagnostic error each year (Newman-Toker et al., 2024)",
    "Stroke, sepsis, pneumonia and blood clots: 4 of the top 5 harm conditions — all acute ICU presentations",
    "Defensive testing: cost, blood draws, delay",
    "47 % of the world has little or no access to diagnostics (Lancet Commission, 2021)",
], w=12)
text(s, 0.6, 5.4, 12, 0.8, [(("Root cause: ", {"bold": True, "color": ACCENT}),
                             ("uncalibrated uncertainty — not knowing how wide the differential should be", {"color": ACCENT}))], size=22)

# 3 ---------------------------------------------------------------- idea
s = slide("A guaranteed differential + a test-ordering policy", kicker="THE IDEA", notes="""
Here's the system. A gradient-boosted model predicts the syndrome from vital signs plus whichever lab bundles have been
ordered. Conformal prediction turns those probabilities into a set — say sepsis, pneumonia, or PE — that is guaranteed
to contain the true diagnosis 90 percent of the time. A policy then decides whether to order the next bundle or stop.
I compare a learned bandit with simple rules. And a learning layer recalibrates the guarantee over time and at new
hospitals. The guarantee has one catch: it only holds if new patients look like the ones it was calibrated on. The
whole project is about testing that catch.""")
img(s, "fig_workflow.png", 0.6, 1.55, h=5.6)
bullets(s, [
    "Estimator trained with random test removal → valid at every stage of a work-up",
    "Conformal set: P(true diagnosis ∈ set) ≥ 90 % — if patients resemble the calibration set",
    "4 orderable bundles: $15 · $35 · $65 · $90",
    "Policy: learned bandit vs. simple rules",
], x=7.4, y=1.9, w=5.5, size=18)

# 4 ---------------------------------------------------------------- data & design
s = slide("Real data, honest design, bets placed in advance", kicker="DATA & METHOD", notes="""
I used MIMIC-IV from Boston and eICU, which covers 208 US hospitals, through BigQuery under my PhysioNet credential.
Splits are chronological, so the test set is later years. Every coverage number has an exact confidence interval,
policy settings were chosen on a separate split, and the bandit was run with five seeds. Most importantly, before the
final experiments I committed ten predictions to a timestamped git commit — so you can see which bets I won and lost.""")
bullets(s, [
    "MIMIC-IV: 33,674 adult ICU admissions (2008–2022) · eICU: 66,754 patients as an unseen population",
    "8 acute syndromes + 'Other' · first-24 h labs in 4 bundles · chronological train / calibrate / test",
    "Exact 95 % confidence intervals · held-out model selection · 5 bandit seeds · paired bootstrap",
    "Explanations evaluated as faithful to data, faithful to model, useful to clinicians",
    ("13 predictions pre-registered in a timestamped commit before the final experiments", {"bold": True, "color": ACCENT}),
], w=12)

# 5 ---------------------------------------------------------------- R1
s = slide("Finding 1 — the policy breaks its own guarantee", kicker="RESULT", notes="""
This is the headline. Where it was calibrated, the guarantee holds: 0.90. Move to later years and it drops to 0.88.
Keep the same years but let the policy choose which tests were ordered — also 0.88. Both together: 0.87. Conditioning
on how many tests were ordered doesn't fix it. What does fix it is recalibrating on the policy's own end states: back
to 0.90. The lesson generalises: a conformal guarantee belongs to the states it was calibrated on, and any adaptive
testing policy changes those states.""")
img(s, "fig_disentangle.png", 0.6, 1.6, w=7.0)
bullets(s, [
    "Calibrated period: 0.901 ✓",
    "Later window: 0.880 · agent's own stopping points: 0.881",
    "Both: 0.872 (CI 0.854–0.889) ✗",
    ("Fix: re-check on the agent's own stopping points → 0.896 ✓", {"bold": True, "color": GREEN}),
], x=8.0, y=2.0, w=4.9)

# 6 ---------------------------------------------------------------- R2
s = slide("Finding 2 — a two-line rule beats the learned bandit", kicker="RESULT", notes="""
The learned bandit saves 133 dollars per patient compared with ordering everything — but it loses eight points of
top-1 accuracy, and its behaviour swings wildly between random seeds. A simple rule — order the cheapest remaining
bundle until the set is small — sits on the frontier everywhere. Exact Shapley values explain why: the cheap Chem/Heme
bundle narrows the differential by almost four diagnoses per hundred dollars, and value per dollar falls in exactly
the order cost rises. The optimal order simply is cheapest-first. This matches Su-In Lee's lab, who found greedy
test selection is hard for reinforcement learning to beat.""")
img(s, "fig_frontier.png", 0.5, 1.6, w=6.6)
bullets(s, [
    "Bandit: −$133 per patient vs ordering everything …",
    "… but −8 pts top-1, −6 pts top-3 (CIs exclude 0)",
    "Unstable: cost $35–$161 across 5 seeds",
    "Cheapest-first matches or beats most agent settings and seeds",
    ("Why? Value per dollar falls exactly as cost rises (next slide)", {"bold": True, "color": ACCENT}),
], x=7.4, y=1.9, w=5.5, size=18)

# 7 ---------------------------------------------------------------- XAI checks
s = slide("Why the simple rule wins: explanations, tested", kicker="EXPLAINABLE AI", notes="""
Explanations are only useful if they're checked. I used the course's three criteria. Faithful to the data: revealing
tests in Shapley order raises the probability of the true diagnosis faster than random or reverse order, even though
the attributions never saw the labels. Faithful to the model: they add up exactly, and they collapse when I retrain on
shuffled labels. Useful to the clinician: a policy built only from the explanations lands on the frontier, and the
top-ranked bundle is the one that corrects the diagnosis twice as often as a random one. One honest caveat: the overall
ranking partly survives label shuffling, so part of it reflects how the model handles missing tests.""")
img(s, "fig_bundle_shapley.png", 0.6, 1.5, w=12.1)
text(s, 0.6, 5.35, 12.2, 2.0, [
    (("Faithful to the data: ", {"bold": True}), ("Shapley order 0.436 vs random 0.364 vs reverse 0.292 — labels never seen", {})),
    (("Faithful to the model: ", {"bold": True}), ("exact (error 10⁻¹⁵) · label-shuffled model: rank correlation 0.11", {})),
    (("Useful to the clinician: ", {"bold": True}), ("explanation-only policy = cheapest-first · top bundle fixes the diagnosis 25 % vs 14 %", {})),
], size=17)

# 8 ---------------------------------------------------------------- R3
s = slide("Finding 3 — a new hospital breaks it for everyone", kicker="RESULT", notes="""
Moving to eICU, coverage falls below target for both White and Black patients. Why? Reweighting MIMIC to look like
eICU on every measured variable would actually raise coverage slightly — most of the drop is unexplained by the data.
And the cardiac bundle carries half as much information at eICU. So the problem isn't that eICU patients look
different; it's that the diagnoses are coded differently there. What fixes it: about 100 local labels, sampled evenly
across groups. What makes it worse: labelling the most uncertain cases — worse than doing nothing, exactly as theory
predicts.""")
img(s, "fig_label_budget.png", 0.5, 1.6, w=6.3)
bullets(s, [
    "eICU coverage: White 0.855 · Black 0.817 (both below 0.90)",
    "Measured differences explain none of the drop (+0.009 of −0.021) → coding or troponin-assay differences",
    "Troponin bundle worth half as much at eICU (0.66 → 0.33 diagnoses removed)",
    ("~100 group-balanced labels restore it; 'most uncertain' labels make it worse", {"bold": True, "color": ACCENT}),
], x=7.1, y=1.9, w=5.8, size=18)

# 9 ---------------------------------------------------------------- prereg
synth_line = "synthetic never beats duplicating real cases (✓) · extra rounds don't help (✓) · calibrating on synthetic over-covers (0.91–0.94), lists 15–40 % longer (✗): useless, not unsafe"
s = slide("Thirteen bets placed in advance: 8 won, 4 lost, 1 split", kicker="PRE-REGISTERED TESTS", notes="""
Here are the bets. Over time, a guarantee set once fails, as predicted. I also predicted that recalibrating or
retraining once per period would fix it — wrong; only continuous feedback held 0.90 in every period. Reweighting to
all patients left the conclusions intact, but couldn't recover the true case mix, which tells us that who gets a full
work-up depends on unmeasured severity. In low-resource test menus, troponin is the one test you can't drop.
Finally, the synthetic-data loop. Synthetic patients never beat simply duplicating the real ones, and repeating the
loop didn't help. I predicted that calibrating on synthetic patients would break the guarantee. Instead it overshot,
to 91 to 94 percent, with lists up to 40 percent longer: not unsafe, but no longer useful.
""")
bullets(s, [
    ("Over time: ", {"bold": True}), "   set-once guarantee fails (✓) · recalibrate/retrain once per period still fails (✗ ✗) · only online feedback holds 0.90, with longer lists (~)",
    ("Beyond the 18 % fully observed: ", {"bold": True}), "   conclusions survive reweighting (✓ ✓) · true case mix not recoverable (✓)",
    ("Low-resource menus: ", {"bold": True}), "   troponin can't be dropped (✓) · Chem/Heme alone leaves ~4.7 diagnoses (✓) · $50 point-of-care keeps top-3 at 0.74 · richest menus most fragile (✗)",
    ("Synthetic data: ", {"bold": True}), "   " + synth_line,
], w=12, size=17)

# 10 --------------------------------------------------------------- model or data? (exploratory)
s = slide("Is it the model or the data? The data", kicker="EXPLORATORY", notes="")
img(s, "fig_headroom.png", 0.6, 1.45, w=12.1)
text(s, 0.6, 5.35, 12.2, 2.0, [
    (("Learner: ", {"bold": True}), ("8 model families, incl. perceptron and online learners: none beats boosted trees · newer online conformal trims lists ≤ 5 %", {})),
    (("Data: ", {"bold": True}), ("bedside, history and wider lab panels: lists 17–26 % shorter, top-1 up to 0.62", {})),
    (("But: ", {"bold": True, "color": ACCENT}), ("coverage at the new hospital falls 0.85 → 0.81 → 0.76; inputs chosen to travel recover only part (0.84)", {"color": ACCENT})),
    (("Why: ", {"bold": True}), ("eICU's two label sources agree on only 62 % of patients; with MIMIC-style codes coverage rises 0.86 → 0.89", {})),
], size=16)

# 11 --------------------------------------------------------------- ethics & takeaway
s = slide("Takeaway — match calibration to deployment", kicker="ETHICS & FUTURE", notes="""
Three ethical points. First, audit fairness by race, but don't use race in the tool — the race-specific fix made things
worse. Second, equal error isn't equal burden: an equity rule sent Black patients for every test and didn't help them.
Third, a self-recalibrating tool is a moving medical device and needs pre-specified update plans, and label-free
monitors aren't enough. The one-sentence takeaway: the guarantee is only as good as the match between where you
calibrate and where you deploy. If I did this again, I'd measure real missed diagnoses — patients whose ED diagnosis
was later revised — and compare against real clinician ordering in the MC-MED emergency dataset. Thank you.""")
bullets(s, [
    "Race-conscious auditing, race-blind deployment (HHS §1557)",
    "Equal error ≠ equal burden: an equity rule sent Black patients for every test ($205 vs $85) with no measurable benefit",
    "A self-recalibrating tool is a moving device: pre-specify updates (FDA PCCP); label-free monitors aren't enough",
], w=12, size=18)
text(s, 0.6, 4.25, 12, 1.2, "A guarantee is only as valid as the match between where it was calibrated and where it is used.",
     size=24, bold=True, color=ACCENT)
text(s, 0.6, 5.5, 12, 1.2, ["Next: real missed diagnoses (ED → discharge revisions) · real clinician ordering (MC-MED) · logic-defined labels across sites",
                            "Code & paper: github.com/viksabnis/ai_healthcare_hrp"], size=16, color=MUTED)

# Speaker notes = the video script (slides/video_script.md is the single source of truth)
_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video_script.md")
if os.path.exists(_script):
    import re
    _secs = re.split(r"\n## ", open(_script).read())[1:]
    for _slide, _sec in zip(prs.slides, _secs[:len(prs.slides)]):
        _paras = [l for l in _sec.splitlines()[1:] if l.strip() and not l.startswith(("---", "- [", "#", "|"))]
        _txt = "\n\n".join(re.sub(r"\*+", "", l).strip() for l in _paras)
        _slide.notes_slide.notes_text_frame.text = _txt

os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
