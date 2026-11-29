"""
Builds slides/high_risk_project.pptx (16:9) from the aggregate figures in results/figures, with speaker notes
timed for an ~9-minute recording. Opens in PowerPoint, Keynote, or Google Slides (File > Import slides).

    python slides/build_slides.py
"""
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
    formatted = []
    for t in items:
        if isinstance(t, str):
            formatted.append(f"•  {t}")
        elif isinstance(t, tuple) and len(t) == 2 and isinstance(t[0], str) and isinstance(t[1], dict):
            formatted.append((f"•  {t[0]}", t[1]))
        elif isinstance(t, tuple) and t:
            formatted.append(((f"•  {t[0][0]}", t[0][1]),) + t[1:])
        else:
            formatted.append(t)
    text(s, x, y, w, 5.2, formatted, size=size)


# 1 ---------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
text(s, 0.8, 2.0, 11.8, 1.2, "When the Test Chooses the Test", size=44, bold=True)
text(s, 0.8, 3.1, 11.8, 0.8, "Conformal differential diagnosis under adaptive testing, drift, and site shift", size=24, color=ACCENT)
text(s, 0.8, 4.4, 11.8, 1.2, ["Vikram Sabnis  ·  AI in Healthcare — High-Risk Project", "MIMIC-IV (33,674 ICU admissions) · eICU (66,754 patients)"], size=18, color=MUTED)

# 2 ---------------------------------------------------------------- why
s = slide("Misdiagnosis and over-testing are the same failure", kicker="WHY IT MATTERS", notes="")
bullets(s, [
    "≈ 795,000 Americans die or are permanently disabled by diagnostic error each year (Newman-Toker et al., 2024)",
    "Stroke, sepsis, pneumonia and blood clots: 4 of the top 5 harm conditions — all acute ICU presentations",
    "Defensive testing: cost, blood draws, delay",
    "47 % of the world has little or no access to diagnostics (Lancet Commission, 2021)",
], w=12)
text(s, 0.6, 5.4, 12, 0.8, [(("Root cause: ", {"bold": True, "color": ACCENT}),
                             ("uncalibrated uncertainty — not knowing how wide the differential should be", {"color": ACCENT}))], size=22)

# 3 ---------------------------------------------------------------- idea
s = slide("A guaranteed differential + a test-ordering policy", kicker="THE IDEA", notes="")
img(s, "fig_workflow.png", 0.6, 1.55, h=5.6)
bullets(s, [
    "Model trained with random test removal → valid at every stage of a work-up",
    "Conformal set: P(true diagnosis ∈ set) ≥ 90 % — if patients resemble the calibration set",
    "4 orderable bundles: $15 · $35 · $65 · $90",
    "Policy: learned agent (LinUCB) vs. simple rules",
], x=7.4, y=1.9, w=5.5, size=18)

# 4 ---------------------------------------------------------------- data & design
s = slide("Real data, honest design, bets placed in advance", kicker="DATA & METHOD", notes="")
bullets(s, [
    "MIMIC-IV: 33,674 adult ICU admissions (2008–2022; 18 % fully observed) · eICU: 66,754 patients (1.6 %; unseen labels)",
    "8 acute syndromes + 'Other' (subsampled ~15 %) · first-24 h labs in 4 bundles · chronological train / cal / test",
    "Exact 95 % confidence intervals · held-out model selection · 5 agent seeds · paired bootstrap",
    "Explanations evaluated as faithful to data, faithful to model, useful to clinicians",
    ("Findings 1–3 exploratory; 13 predictions pre-registered in a timestamped commit before follow-up tests", {"bold": True, "color": ACCENT}),
], w=12)

# 5 ---------------------------------------------------------------- R1
s = slide("Finding 1 — the policy breaks its own guarantee", kicker="RESULT", notes="")
img(s, "fig_disentangle.png", 0.6, 1.6, w=7.0)
bullets(s, [
    "Calibrated period: 0.901 ✓",
    "Later window: 0.880 · agent's own stopping points: 0.881",
    "Both: 0.872 (CI 0.854–0.889) ✗",
    ("Fix: re-check on the agent's own stopping points → 0.896 ✓", {"bold": True, "color": GREEN}),
], x=8.0, y=2.0, w=4.9)

# 6 ---------------------------------------------------------------- R2
s = slide("Finding 2 — a two-line rule matches the learned agent", kicker="RESULT", notes="")
img(s, "fig_frontier.png", 0.5, 1.6, w=6.6)
bullets(s, [
    "Agent: −$133 per patient vs ordering everything …",
    "… but −8 pts top-1, −6 pts top-3 (CIs exclude 0)",
    "Unstable: cost $35–$161 across 5 seeds",
    "Cheapest-first matches or exceeds most agent settings and seeds",
    ("Why? Under $15–$90 bundle prices, value per dollar falls as cost rises (next slide)", {"bold": True, "color": ACCENT}),
], x=7.4, y=1.9, w=5.5, size=18)

# 7 ---------------------------------------------------------------- XAI checks
s = slide("Why the simple rule works: explanations, tested", kicker="EXPLAINABLE AI", notes="")
img(s, "fig_bundle_shapley.png", 0.6, 1.5, w=12.1)
text(s, 0.6, 5.35, 12.2, 2.0, [
    (("Faithful to the data: ", {"bold": True}), ("Shapley order 0.436 vs random 0.364 vs reverse 0.292 — labels never seen", {})),
    (("Faithful to the model: ", {"bold": True}), ("exact (error 10⁻¹⁵) · label-shuffled model: rank correlation 0.11", {})),
    (("Useful to the clinician: ", {"bold": True}), ("explanation-only policy = cheapest-first · top bundle fixes the diagnosis 25 % vs 14 %", {})),
], size=17)

# 8 ---------------------------------------------------------------- R3
s = slide("Finding 3 — eICU breaks it for White & Black patients", kicker="RESULT", notes="")
img(s, "fig_label_budget.png", 0.5, 1.6, w=6.3)
bullets(s, [
    "eICU coverage: White 0.855 · Black 0.817 (both CIs < 0.90; Other/Unknown 0.861, wide CI)",
    "Measured differences explain none of the drop (+0.009 of −0.021) → coding or troponin-assay differences",
    "Troponin bundle worth half as much at eICU (0.66 → 0.33 diagnoses removed)",
    ("~100 group-balanced labels lift worst group near 0.90 (wider lists); 'most uncertain' makes it worse", {"bold": True, "color": ACCENT}),
], x=7.1, y=1.9, w=5.8, size=18)

# 9 ---------------------------------------------------------------- prereg
synth_line = "synthetic never beats duplicating real cases (✓) · extra rounds don't help (✓) · calibrating on synthetic over-covers (0.91–0.94), lists 16–43 % longer (✗): useless, not unsafe"
s = slide("Thirteen bets placed in advance: 8 won, 4 lost, 1 split", kicker="PRE-REGISTERED TESTS", notes="")
bullets(s, [
    (("Over time: ", {"bold": True}), ("set-once guarantee fails (✓) · recalibrate/retrain once per period still fails (✗ ✗) · only online feedback holds 0.90, with longer lists (~)", {})),
    (("Beyond the 18 % fully observed: ", {"bold": True}), ("conclusions survive reweighting (✓ ✓) · true case mix not recoverable (✓)", {})),
    (("Low-resource menus: ", {"bold": True}), ("troponin can't be dropped (✓) · Chem/Heme alone leaves ~4.7 diagnoses (✓) · $50 point-of-care keeps top-3 at 0.74 · richest menus most fragile (✗)", {})),
    (("Synthetic data: ", {"bold": True}), (synth_line, {})),
], w=12, size=17)

# 10 --------------------------------------------------------------- model or data? (exploratory)
s = slide("Is it the model or the data? The data", kicker="EXPLORATORY", notes="")
img(s, "fig_headroom.png", 0.6, 1.45, w=12.1)
text(s, 0.6, 5.35, 12.2, 2.0, [
    (("Learner: ", {"bold": True}), ("8 models (6 families), incl. perceptron & online learners: none beats boosted trees · newer online conformal trims lists < 4 % on avg", {})),
    (("Data: ", {"bold": True}), ("richer inputs: lists 17–26 % shorter, but eICU coverage falls 0.85 → 0.81 → 0.76 (recording differences)", {})),
    (("Labels: ", {"bold": True, "color": ACCENT}), ("eICU's two label sources agree on 62 % (n=694); MIMIC codes lift base coverage 0.86 → 0.89 (richer 0.82–0.83; more 'Other')", {"color": ACCENT})),
], size=16)

# 11 --------------------------------------------------------------- ethics & takeaway
s = slide("Takeaway — match calibration to deployment", kicker="ETHICS & FUTURE", notes="")
bullets(s, [
    "Race excluded from inputs (used in training marginals & audits); age & sex audited (HHS §1557: base MIMIC CIs include 0.90)",
    "Equal error ≠ equal burden: an equity rule sent Black patients (and small Other/Unknown) for every test ($205 vs $85 without it) with no benefit",
    "A self-recalibrating tool is a moving device: pre-specify device updates (FDA PCCP); label-free monitors detect shift late or unreliably",
], w=12, size=17)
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
