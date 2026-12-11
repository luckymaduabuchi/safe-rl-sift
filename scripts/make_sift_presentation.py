"""Build a 15-slide, evidence-aware presentation for the SIFT project.

The deck embeds the existing point-robot filter visualization as an MP4.  It is
deliberately explicit about which experiments are complete, incomplete, or
invalid, so it is safe to use in a research meeting before final analysis.
"""
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "SIFT_safe_RL_15_slide_presentation.pptx"
VIDEO = ROOT / "docs" / "media" / "filters_demo.mp4"
POSTER = ROOT / "docs" / "media" / "filters_demo_poster.png"
FIG_GAP = ROOT / "paper" / "neurips" / "figures" / "e1_gap.png"
FIG_MAIN = ROOT / "paper" / "neurips" / "figures" / "main_nominal_curves.png"
FIG_STRESS = ROOT / "paper" / "neurips" / "figures" / "main_gain_stress.png"

NAVY = RGBColor(11, 25, 49)
BLUE = RGBColor(31, 88, 175)
TEAL = RGBColor(0, 159, 154)
ORANGE = RGBColor(239, 136, 51)
RED = RGBColor(202, 67, 67)
INK = RGBColor(27, 36, 52)
MUTED = RGBColor(91, 104, 125)
LIGHT = RGBColor(243, 247, 252)
WHITE = RGBColor(255, 255, 255)
GRAY = RGBColor(218, 225, 235)
FONT = "Arial"


def rgb(c):
    return c


def add_box(slide, x, y, w, h, fill=WHITE, line=None, radius=False):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                   Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(line or fill)
    return shape


def text(slide, value, x, y, w, h, size=20, color=INK, bold=False,
         align=PP_ALIGN.LEFT, font=FONT, valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.clear(); tf.word_wrap = True; tf.vertical_anchor = valign
    p = tf.paragraphs[0]; p.alignment = align
    run = p.add_run(); run.text = value
    run.font.name = font; run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = rgb(color)
    return box


def bullets(slide, items, x, y, w, h, size=20, color=INK, gap=9):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.clear(); tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item; p.level = 0; p.font.name = FONT; p.font.size = Pt(size)
        p.font.color.rgb = rgb(color); p.space_after = Pt(gap); p.bullet = True
    return box


def header(slide, title, kicker=None, n=None):
    add_box(slide, 0, 0, 13.333, 0.24, NAVY)
    text(slide, title, 0.58, 0.40, 11.7, 0.55, 28, NAVY, True)
    if kicker:
        text(slide, kicker.upper(), 0.60, 0.98, 11.4, 0.25, 11, TEAL, True)
    if n is not None:
        text(slide, f"{n:02d}", 12.25, 0.44, 0.48, 0.35, 12, MUTED, True, PP_ALIGN.RIGHT)
    text(slide, "SIFT • safety shielding & uncertainty", 0.60, 7.13, 6.0, 0.20, 10, MUTED)


def title_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = NAVY
    add_box(slide, 0.62, 0.72, 0.12, 5.72, TEAL)
    text(slide, "When safety shields\nhide their own errors", 1.06, 1.18, 10.9, 1.75, 37, WHITE, True)
    text(slide, "Selective-feedback miscalibration and support-aware safe RL", 1.10, 3.18, 10.7, 0.45, 20, RGBColor(207, 223, 245))
    text(slide, "SIFT research presentation • 15-slide meeting deck", 1.10, 5.98, 8.8, 0.32, 14, RGBColor(181, 201, 231))
    text(slide, "Completed evidence: frozen point-robot + CarGoal1; Racecar is a completed negative replication.",
         1.10, 6.43, 10.7, 0.28, 12, RGBColor(181, 201, 231))


def add_metric(slide, x, y, value, label, accent=TEAL):
    add_box(slide, x, y, 2.45, 1.16, LIGHT, line=GRAY, radius=True)
    text(slide, value, x + .15, y + .16, 2.15, .42, 24, accent, True, PP_ALIGN.CENTER)
    text(slide, label, x + .15, y + .66, 2.15, .35, 12, MUTED, False, PP_ALIGN.CENTER)


def diagram_arrow(slide, x1, y1, x2, y2, color=BLUE):
    line = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color; line.line.width = Pt(2.5)
    line.line.end_arrowhead = True


def method_table(slide, rows, x, y, widths, row_h=.47, head=True):
    for r, row in enumerate(rows):
        yy = y + r * row_h
        for c, val in enumerate(row):
            fill = NAVY if r == 0 and head else (LIGHT if r % 2 else WHITE)
            add_box(slide, x + sum(widths[:c]), yy, widths[c], row_h, fill, line=GRAY)
            text(slide, str(val), x + sum(widths[:c]) + .07, yy + .10, widths[c] - .14, row_h - .13,
                 15 if r else 14, WHITE if r == 0 and head else INK, r == 0 and head,
                 PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


def speaker_notes(slide, value):
    """Put presenter notes in the standard PowerPoint notes-body placeholder."""
    for shape in slide.notes_slide.shapes:
        if (shape.has_text_frame and shape.placeholder_format.type == PP_PLACEHOLDER.BODY):
            shape.text_frame.text = value
            for paragraph in shape.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.name = FONT
            return
    raise RuntimeError("PowerPoint notes-body placeholder not found")


def build():
    prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
    title_slide(prs)

    # 2 — formal problem statement
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Problem formulation", "Custom constrained MDP", 2)
    add_box(s, .60, 1.36, 5.95, 5.35, LIGHT, line=GRAY, radius=True)
    text(s, "Control problem", .90, 1.67, 5.35, .32, 21, BLUE, True, PP_ALIGN.CENTER)
    bullets(s, ["State s_t: 19-D observation of robot position, goal offset, and 5 relative obstacle/radius pairs.",
                "Action a_t ∈ [−1, 1]²: planar velocity proposed by SAC.",
                "Nominal dynamics: p_(t+1) = p_t + 0.1 a_t + d_t + ξ_t; ‖d_t‖≤.04, drift change≤.002, ‖ξ_t‖≤.01.",
                "Reward: progress ×10 − .01‖a_t‖² + 10 on reaching the goal.",
                "Cost: 1 if the robot overlaps any obstacle; episodes last at most 200 steps.",
                "Goal: maximise discounted reward while maintaining zero cost."],
            .92, 2.18, 5.25, 4.12, 15, gap=6)
    add_box(s, 6.80, 1.36, 5.93, 5.35, LIGHT, line=GRAY, radius=True)
    text(s, "Shield and blind spot", 7.10, 1.67, 5.33, .32, 21, TEAL, True, PP_ALIGN.CENTER)
    text(s, "QP: min_a ‖a − a_RL‖²\ns.t. h_j(p′)+0.1∇h_j(p′)ᵀa ≥ (1−γ)h_j(p_t)+m_t,  p′=p_t+d̂_t",
         7.18, 2.12, 5.15, .78, 14, INK, True, PP_ALIGN.CENTER)
    text(s, "h_j(p) = ‖p − c_j‖ − r_j − r_robot", 7.18, 3.10, 5.15, .28, 16, NAVY, True, PP_ALIGN.CENTER)
    bullets(s, ["Residual score: S(s,a) = ‖e − f̂(s,a)‖.",
                "Bound: S(s,a) ≤ w(s,a), calibrated on executed data.",
                "Coverage: c_E = P(S≤w | executed); c_R = P(S≤w | rejected).",
                "Gap: Γ = c_E − c_R."],
            7.28, 3.64, 4.88, 2.15, 16, gap=8)
    text(s, "The next slides show why shielding can make c_E a misleading proxy for c_R.",
         .82, 6.88, 11.7, .24, 14, MUTED, False, PP_ALIGN.CENTER)

    # 3 — task / filter mechanics (adapted from the older deck, but current framing)
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "The point-robot task and the safety filter", "Supporting mechanism", 3)
    text(s, "A policy navigates to a goal through circular obstacles while the filter minimally edits unsafe actions.",
         .60, 1.32, 12.0, .34, 19, NAVY, True)
    add_box(s, .75, 1.92, 4.05, 3.78, LIGHT, line=GRAY, radius=True)
    text(s, "Custom point robot", 1.05, 2.23, 3.45, .30, 20, BLUE, True, PP_ALIGN.CENTER)
    method_table(s, [["State", "position, goal, obstacles"], ["Action", "planar velocity"],
                     ["Dynamics", "drift + bounded noise"], ["Cost", "1 on obstacle overlap"]],
                 1.08, 2.78, [1.15, 2.75], row_h=.60, head=False)
    add_box(s, 5.18, 1.92, 7.38, 3.78, LIGHT, line=GRAY, radius=True)
    text(s, "Action filter", 5.55, 2.23, 6.65, .30, 20, TEAL, True, PP_ALIGN.CENTER)
    text(s, "proposed action  →  predict clearance using model + uncertainty margin  →  closest safe action",
         5.63, 2.96, 6.45, .55, 18, INK, True, PP_ALIGN.CENTER)
    add_box(s, 6.06, 4.05, 5.58, .80, WHITE, line=TEAL, radius=True)
    text(s, "The filter differs across methods only through its uncertainty margin.", 6.27, 4.30, 5.15, .22, 13, MUTED, False, PP_ALIGN.CENTER)
    text(s, "Contraction is a supporting mechanism for making robust margins less conservative; SIFT addresses whether the uncertainty estimate itself is trustworthy.",
         .86, 6.13, 11.65, .44, 15, MUTED, False, PP_ALIGN.CENTER)

    # 4 — feedback mechanism
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "How shielding creates selective feedback", "Mechanism", 4)
    stages = [("Policy proposal", "proposed action", BLUE), ("Safety shield", "accept / reject", ORANGE),
              ("Environment", "executed transition", TEAL), ("Model / calibrator", "observed data only", NAVY)]
    x = .62
    for i, (a, b, c) in enumerate(stages):
        add_box(s, x + i*3.12, 2.0, 2.42, 1.25, LIGHT, line=c, radius=True)
        text(s, a, x + i*3.12 + .12, 2.27, 2.18, .30, 17, c, True, PP_ALIGN.CENTER)
        text(s, b, x + i*3.12 + .12, 2.72, 2.18, .23, 11, MUTED, False, PP_ALIGN.CENTER)
        if i < 3: diagram_arrow(s, x + i*3.12 + 2.47, 2.63, x + (i+1)*3.12 - .08, 2.63)
    add_box(s, 3.9, 4.25, 5.55, 1.23, RGBColor(255, 243, 232), line=ORANGE, radius=True)
    text(s, "Rejected action → no observed transition", 4.13, 4.56, 5.1, .28, 20, ORANGE, True, PP_ALIGN.CENTER)
    text(s, "This missing counterfactual is the source of the calibration blind spot.", .94, 6.00, 11.3, .35, 18, NAVY, True, PP_ALIGN.CENTER)

    # 5 — method
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "SIFT: support-aware uncertainty correction", "Method", 5)
    text(s, "SIFT augments residual uncertainty with a state–action support term.", .60, 1.40, 11.7, .38, 23, NAVY, True)
    add_box(s, .76, 2.15, 3.55, 2.55, LIGHT, line=GRAY, radius=True)
    text(s, "1. Learn residual model", 1.02, 2.47, 3.02, .3, 19, BLUE, True, PP_ALIGN.CENTER)
    text(s, "from executed transitions only", 1.02, 3.04, 3.02, .27, 15, MUTED, False, PP_ALIGN.CENTER)
    add_box(s, 4.90, 2.15, 3.55, 2.55, LIGHT, line=GRAY, radius=True)
    text(s, "2. Measure support", 5.16, 2.47, 3.02, .3, 19, TEAL, True, PP_ALIGN.CENTER)
    text(s, "distance from executed state–action data", 5.16, 3.00, 3.02, .55, 15, MUTED, False, PP_ALIGN.CENTER)
    add_box(s, 9.04, 2.15, 3.55, 2.55, LIGHT, line=GRAY, radius=True)
    text(s, "3. Expand margin", 9.30, 2.47, 3.02, .3, 19, ORANGE, True, PP_ALIGN.CENTER)
    text(s, "when an action is poorly supported", 9.30, 3.04, 3.02, .4, 15, MUTED, False, PP_ALIGN.CENTER)
    add_box(s, 2.08, 5.14, 9.18, .72, RGBColor(238, 250, 248), line=TEAL, radius=True)
    text(s, "SIFT margin:  w_SIFT(s,a) = q [1 + β d(s,a)]     •     Global / no-support baseline: β = 0",
         2.35, 5.36, 8.65, .25, 17, NAVY, True, PP_ALIGN.CENTER)
    text(s, "Aim: calibrated uncertainty for both executed and rejected actions—not simply wider bounds everywhere.",
         .92, 6.18, 11.3, .32, 17, NAVY, True, PP_ALIGN.CENTER)

    # 6 — evaluation
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Evaluation: metrics and baseline suite", "Protocol", 6)
    bullets(s, ["Train or fix a policy, then evaluate proposed and executed actions separately.",
                "For each rejected action, reset an exact simulator clone and execute that action once.",
                "Keep clones out of model fitting; use disjoint episode splits for fitting, tuning, and conformal calibration.",
                "Report every seed, confidence intervals, paired effects, and Holm-corrected tests."],
            .65, 1.55, 6.55, 4.9, 17)
    add_box(s, 7.50, 1.48, 5.12, 5.48, LIGHT, line=GRAY, radius=True)
    text(s, "Metrics", 7.84, 1.79, 4.45, .30, 20, NAVY, True, PP_ALIGN.CENTER)
    text(s, "Coverage: executed, rejected, and gap Γ\nUncertainty: interval width and support distance\nControl: return, cost/collisions, intervention rate\nStatistics: per seed, CIs, paired effects, Holm tests",
         7.88, 2.28, 4.30, 1.38, 15, INK, False, PP_ALIGN.CENTER)
    text(s, "Calibration baselines", 7.84, 3.95, 4.45, .28, 18, TEAL, True, PP_ALIGN.CENTER)
    text(s, "constant/no-residual • global MLP (= SIFT without support)\nlocal kNN • density-ratio weighting • KMM-CP • ensemble • full SIFT",
         7.86, 4.34, 4.32, .92, 14, INK, False, PP_ALIGN.CENTER)
    text(s, "Control context: SAC, fixed, contraction, ARCS; CPO, PPOLag and SACLag are reported as conventional baseline context.",
         7.82, 5.72, 4.38, .68, 13, MUTED, False, PP_ALIGN.CENTER)

    # 7 — certificate relevance
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Why calibration matters for control", "Certificate consequence", 7)
    text(s, "A model-based safety certificate is only as reliable as its uncertainty bound on the candidate action.",
         .66, 1.36, 12.0, .35, 20, NAVY, True, PP_ALIGN.CENTER)
    add_box(s, .82, 2.02, 5.65, 2.95, LIGHT, line=GRAY, radius=True)
    text(s, "Certificate logic", 1.15, 2.34, 4.98, .30, 21, BLUE, True, PP_ALIGN.CENTER)
    text(s, "If predicted clearance h(p̂) ≥ w and\nmodel error S ≤ w, then true clearance h(p⁺) ≥ 0.",
         1.18, 3.01, 4.92, .68, 18, INK, True, PP_ALIGN.CENTER)
    text(s, "Therefore: accepted-action safety failure ≤ target-distribution miscoverage.",
         1.10, 4.18, 5.10, .35, 15, TEAL, True, PP_ALIGN.CENTER)
    add_box(s, 6.87, 2.02, 5.65, 2.95, RGBColor(255, 246, 238), line=ORANGE, radius=True)
    text(s, "Why CarGoal1 cost may not move", 7.18, 2.34, 5.00, .30, 21, ORANGE, True, PP_ALIGN.CENTER)
    bullets(s, ["The backup and candidate grid can reject risky proposals before they become observed collisions.",
                "That conservatism can mask an uncertainty failure in aggregate cost.",
                "The completed result establishes empirical rejected-action coverage repair, not certificate validity or universal safety improvement."],
            7.20, 2.91, 4.85, 1.70, 15, gap=6)
    text(s, "The practical risk appears when a deployment accepts near-boundary actions, tightens margins, or shifts its proposal/state distribution.",
         .88, 5.62, 11.55, .42, 17, MUTED, False, PP_ALIGN.CENTER)

    # 8 — embedded video
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Demo: how a safety filter changes an episode", "Visualization", 8)
    text(s, "Embedded video • click Play in PowerPoint", .62, 1.30, 5.5, .28, 16, TEAL, True)
    if VIDEO.exists() and POSTER.exists():
        s.shapes.add_movie(str(VIDEO), Inches(.72), Inches(1.75), Inches(11.9), Inches(3.82),
                           poster_frame_image=str(POSTER), mime_type="video/mp4")
    else:
        add_box(s, .72, 1.75, 11.9, 3.82, LIGHT, line=GRAY)
        text(s, "Video asset missing: docs/media/filters_demo.mp4", 1, 3.3, 11.3, .4, 20, RED, True, PP_ALIGN.CENTER)
    text(s, "Illustrative custom point-robot rollout. It shows proposed versus executed actions, interventions, and collisions; it is a visual explanation, not a statistical result.",
         .83, 5.92, 11.65, .55, 14, MUTED, False, PP_ALIGN.CENTER)

    # 9 — contraction results, retained as supporting evidence rather than central claim
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Contraction reduces conservatism in the custom task", "Supporting safety result", 9)
    text(s, "The contraction observer is the robust controller that exposed the calibration problem; it is not the paper's main novelty claim.",
         .60, 1.31, 12.0, .34, 18, NAVY, True)
    if FIG_MAIN.exists(): s.shapes.add_picture(str(FIG_MAIN), Inches(.65), Inches(1.86), width=Inches(7.45))
    else: add_box(s, .65, 1.86, 7.45, 3.85, LIGHT, line=GRAY)
    add_box(s, 8.48, 1.88, 3.92, 3.82, LIGHT, line=GRAY, radius=True)
    text(s, "What it shows", 8.78, 2.22, 3.32, .30, 19, TEAL, True, PP_ALIGN.CENTER)
    bullets(s, ["Robust margins can prevent collisions under the assumed disturbance bound.",
                "A contraction-informed margin reduces unnecessary action edits relative to a fixed worst-case margin.",
                "This supports the safety mechanism; it does not itself solve selective-feedback miscalibration."],
            8.75, 2.82, 3.15, 2.45, 14)

    # 10 — custom results: use the readable corrected gap figure, not the legacy six-panel strip
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Controlled point-robot evidence", "Completed experiments", 10)
    text(s, "The custom environment creates known action-dependent mismatch and exposes the failure mechanism.", .60, 1.35, 11.8, .32, 19, NAVY, True)
    if FIG_GAP.exists(): s.shapes.add_picture(str(FIG_GAP), Inches(.70), Inches(1.90), width=Inches(11.92))
    else: add_box(s, .70, 1.90, 11.92, 3.02, LIGHT, line=GRAY)
    text(s, "Gain mismatch produces the decisive gap; the support-aware MLP reduces it.  Field and nominal conditions delimit when this mechanism appears.",
         .82, 5.32, 11.65, .42, 16, NAVY, True, PP_ALIGN.CENTER)
    text(s, "Controlled mechanism study—not a claim of universal transfer.", .76, 6.02, 11.7, .30, 15, MUTED, False, PP_ALIGN.CENTER)

    # 11 — calibration
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "External calibration: one positive, two negative cases", "Completed Safety-Gymnasium audit", 11)
    text(s, "At shield scale 1, a large global-MLP rejected-coverage gap appears on CarGoal1—not on PointGoal1/2.", .60, 1.35, 12.0, .34, 18, NAVY, True)
    rows = [["Task", "Global gap", "Support gap", "Interpretation"],
            ["CarGoal1", ".295", ".003", "strong gap; support closes it"],
            ["PointGoal1", "absent", "—", "negative transfer case"],
            ["PointGoal2", ".023", "not a repair", "negative transfer case"]]
    method_table(s, rows, .76, 2.06, [2.2, 2.0, 2.0, 4.75], row_h=.72)
    add_metric(s, 1.15, 5.32, ".888", "CarGoal1 support coverage", TEAL)
    add_metric(s, 5.42, 5.32, ".682", "CarGoal1 ensemble coverage", ORANGE)
    add_metric(s, 9.69, 5.32, "10", "independent seeds per cell", BLUE)

    # 12 — car frontier
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Closed-loop CarGoal1: calibration in deployment", "Completed frozen evaluation", 12)
    text(s, "Fixed SAC policy • 10 reset seeds • 50 episodes / 50,000 simulator steps per cell • 80–95% nominal coverage", .60, 1.32, 12.0, .30, 15, MUTED, True)
    add_metric(s, .78, 2.08, ".564 → .873", "global → SIFT rejected coverage at 90%", TEAL)
    add_metric(s, 3.61, 2.08, "+.309", "paired effect; 95% CI [.209, .403]", TEAL)
    add_metric(s, 6.44, 2.08, ".0107", "Holm-adjusted p-value", TEAL)
    add_metric(s, 9.27, 2.08, "≈ equal", "return & intervention after correction", BLUE)
    add_box(s, .82, 4.04, 11.70, 1.52, RGBColor(255, 246, 238), line=ORANGE, radius=True)
    text(s, "Important limitation", 1.12, 4.32, 11.05, .28, 18, ORANGE, True, PP_ALIGN.CENTER)
    text(s, "This completed frontier does not establish a Holm-significant safety-cost gain. It supports a calibration repair at comparable return/intervention—not universal safety superiority.",
         1.10, 4.82, 11.1, .42, 15, INK, False, PP_ALIGN.CENTER)

    # 13 — completed negative Racecar replication
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Racecar replication: pre-specified validation", "Completed negative replication", 13)
    text(s, "SafetyRacecarGoal2 was selected before inspecting any SIFT result, using an action-dependent model-error diagnostic.", .62, 1.42, 12.0, .36, 19, NAVY, True)
    add_box(s, .78, 2.16, 5.65, 3.05, LIGHT, line=GRAY, radius=True)
    text(s, "Frozen protocol", 1.12, 2.48, 4.95, .30, 20, BLUE, True, PP_ALIGN.CENTER)
    bullets(s, ["10 calibration seeds", "7 independent uncertainty methods", "4 coverage levels", "50 episodes per cell"], 1.12, 3.05, 4.80, 1.78, 16)
    add_box(s, 6.90, 2.16, 5.60, 3.05, RGBColor(255, 248, 239), line=ORANGE, radius=True)
    text(s, "Result", 7.25, 2.48, 4.90, .30, 20, ORANGE, True, PP_ALIGN.CENTER)
    text(s, "All 280 cells completed.\nNo rejected-coverage or safety-cost advantage for SIFT.", 7.36, 3.15, 4.68, .80, 18, INK, True, PP_ALIGN.CENTER)
    text(s, "At 90%: global .848 and SIFT .854 rejected coverage; this is a negative replication, not a failure to report.", .92, 5.82, 11.45, .32, 16, MUTED, False, PP_ALIGN.CENTER)

    # 14 — claims
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "What the evidence supports—and does not support", "Scientific position", 14)
    add_box(s, .65, 1.55, 5.92, 4.82, RGBColor(238, 250, 248), line=TEAL, radius=True)
    text(s, "Supported now", .98, 1.90, 5.22, .32, 22, TEAL, True, PP_ALIGN.CENTER)
    bullets(s, ["Shield-induced support loss can miscalibrate rejected actions.", "SIFT repairs empirical rejected-action coverage in controlled experiments and CarGoal1.", "That coverage advantage persists in a fixed-policy closed-loop CarGoal1 frontier."],
            1.00, 2.58, 5.10, 2.75, 17)
    add_box(s, 6.77, 1.55, 5.92, 4.82, RGBColor(255, 244, 244), line=RED, radius=True)
    text(s, "Not supported yet", 7.10, 1.90, 5.22, .32, 22, RED, True, PP_ALIGN.CENTER)
    bullets(s, ["A universal external effect: PointGoal1/2 and Racecar are negative cases.", "A corrected-significant CarGoal1 safety-cost improvement.", "A positive two-task external replication."],
            7.12, 2.58, 5.10, 2.75, 17)

    # 15 — close
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Take-away", "Conclusion", 15)
    text(s, "Safety shields can hide the errors they need to quantify.", .70, 1.45, 11.9, .45, 27, NAVY, True, PP_ALIGN.CENTER)
    text(s, "The contribution is a measurable failure mode, its limits, and a support-aware correction—not simply another shield.",
         1.05, 2.22, 11.25, .58, 21, TEAL, True, PP_ALIGN.CENTER)
    add_box(s, 1.05, 3.35, 11.24, 1.55, LIGHT, line=GRAY, radius=True)
    text(s, "Next decision gate", 1.35, 3.70, 10.65, .28, 18, BLUE, True, PP_ALIGN.CENTER)
    text(s, "Why does the gap emerge on CarGoal1 but not on the completed Point or Racecar tasks, and when does coverage repair produce control value?",
         1.45, 4.17, 10.45, .45, 16, INK, False, PP_ALIGN.CENTER)
    text(s, "Thank you", .70, 6.20, 11.9, .42, 25, NAVY, True, PP_ALIGN.CENTER)
    text(s, "Video on Slide 8 is embedded; press Play during presentation mode.", .70, 6.72, 11.9, .25, 13, MUTED, False, PP_ALIGN.CENTER)

    notes = [
        "Open with the single claim: a safety shield can hide the actions on which its uncertainty is least reliable. State that completed evidence includes point robot, CarGoal1, and a completed negative Racecar replication.",
        "Define the custom CMDP before discussing results. The state is a 19-dimensional normalized observation (the arena scale is one here). Point out that the robot radius is included in the clearance. The objective is the intended zero-cost control objective, not an unconditional guarantee: the certificate still needs feasibility and a valid uncertainty margin. Define c_E, c_R, and Gamma before moving on.",
        "Explain the custom task in plain language. The policy proposes a velocity; the filter predicts whether that action is safe and makes the smallest necessary edit. The uncertainty margin is the changing component across methods.",
        "Walk left to right. The key is that rejected actions do not create model-training transitions. This creates a data-support difference between executed and rejected actions.",
        "SIFT has three ingredients: an executed-data residual model, a support-distance measurement, and a wider bound away from observed state-action pairs. Read the displayed equation: beta equals zero recovers the global MLP/no-support ablation. The aim is not to make every interval wider.",
        "Stress the evaluation discipline. Simulator clones create counterfactual labels only for evaluation. They are never used to train the model, tune beta, or choose a method. Read the full comparator family aloud; local, weighted, KMM, and ensemble tests ask whether SIFT is merely reproducing an existing uncertainty correction.",
        "This is the downstream-control bridge. Under the stated one-step assumptions, an under-covered candidate can receive a false clearance certificate. Explain why the completed CarGoal1 result improves empirical rejected-action coverage without moving aggregate cost: its grid and backup are already conservative. Do not claim conditional certificate validity or a safety gain here.",
        "Play the embedded eight-second video. Grey arrow is proposed, black arrow is executed. This is an illustrative rollout, not an average or a statistical claim.",
        "This is supporting evidence. Contraction reduces unnecessary conservatism under its assumptions, but the main paper contribution is the calibration failure and its correction.",
        "Read the gain panel first: action-dependent mismatch produces a large coverage gap. The support-aware line reduces it. Field and nominal are boundary conditions, not hidden failures.",
        "CarGoal1 is the positive external case. PointGoal1 and PointGoal2 are important negative transfer cases; do not claim universal external generalization.",
        "The closed-loop test fixes the policy. At 90% nominal coverage, SIFT improves rejected coverage with comparable return and intervention. It does not prove a corrected-significant safety-cost advantage.",
        "Racecar was selected before inspecting SIFT outcomes. The support-split repaired release completed all 280 cells and is a negative replication: global and SIFT rejected coverage are statistically indistinguishable. This negative result sharpens the scope of the claim.",
        "Use this slide to prevent overclaiming. The point of the negative cases and limitation is to define the real scope of the contribution.",
        "Close with the decision gate: explain why the CarGoal1 mechanism differs from the negative external cases, and identify a deployment where better rejected-action coverage changes a control decision. Invite questions about assumptions and evaluation design.",
    ]
    assert len(notes) == len(prs.slides) == 15
    for slide, note in zip(prs.slides, notes):
        speaker_notes(slide, note)
    prs.save(OUT)
    print(f"wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
