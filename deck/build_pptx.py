"""Build the 11-slide PowerPoint version of the project deck.

Run from the project root:

    .venv\\Scripts\\python.exe deck\\build_pptx.py

Writes deck/depression_speech_deck.pptx (16:9, 11 slides). Content and numbers come from
artifacts/reports/metrics.json and artifacts/reports/experiments.md.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

NAVY = RGBColor(0x0D, 0x24, 0x40)
NAVY_2 = RGBColor(0x14, 0x32, 0x4F)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
TEAL_LIGHT = RGBColor(0x14, 0xB8, 0xA6)
INK = RGBColor(0x33, 0x47, 0x5A)
MUTED = RGBColor(0x7B, 0x88, 0x98)
WASH = RGBColor(0xF2, 0xF6, 0xF9)
BORDER = RGBColor(0xDB, 0xE3, 0xEA)
WARN = RGBColor(0xB4, 0x53, 0x09)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE_TEAL = RGBColor(0xE9, 0xF4, 0xF2)

FONT = "Segoe UI"
W, H = 13.333, 7.5
MARGIN = 0.6
BODY_W = W - 2 * MARGIN


def textbox(slide, x, y, w, h):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    return tf


def para(tf, text, size=12, bold=False, color=INK, first=False, space_after=3,
         bullet=None, line_spacing=1.1, align=PP_ALIGN.LEFT):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    p.text = (bullet + " " if bullet else "") + text
    for run in p.runs:
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = FONT
    return p


def header(slide, kicker, title, number):
    tf = textbox(slide, MARGIN, 0.32, 9.5, 0.3)
    para(tf, kicker.upper(), 10.5, bold=True, color=TEAL, first=True, space_after=0)
    tf = textbox(slide, MARGIN, 0.58, 11.2, 0.62)
    para(tf, title, 25, bold=True, color=NAVY, first=True, space_after=0, line_spacing=1.0)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MARGIN), Inches(1.24),
                                  Inches(0.55), Inches(0.035))
    line.fill.solid()
    line.fill.fore_color.rgb = TEAL
    line.line.fill.background()
    tf = textbox(slide, W - MARGIN - 1.2, 0.34, 1.2, 0.3)
    para(tf, number, 9.5, bold=True, color=MUTED, first=True, space_after=0,
         align=PP_ALIGN.RIGHT)


def footer(slide, page):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MARGIN), Inches(7.02),
                                  Inches(BODY_W), Inches(0.012))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()
    tf = textbox(slide, MARGIN, 7.1, 7.5, 0.25)
    para(tf, "Depression Severity Prediction from Speech Signals", 8.5, color=MUTED,
         first=True, space_after=0)
    tf = textbox(slide, W - MARGIN - 4.6, 7.1, 4.6, 0.25)
    para(tf, "Research prototype — not a medical device" + f"    ·    {page} / 11", 8.5,
         bold=True, color=MUTED, first=True, space_after=0, align=PP_ALIGN.RIGHT)


def card(slide, x, y, w, h, title, lines, title_color=TEAL, fill=WASH):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = BORDER
    shape.line.width = Pt(0.75)
    shape.adjustments[0] = 0.05
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.12)
    tf.margin_bottom = Inches(0.1)
    para(tf, title.upper(), 9.5, bold=True, color=title_color, first=True, space_after=5)
    for line in lines:
        para(tf, line, 10.5, color=INK, space_after=3)
    return shape


def band(slide, x, y, w, h, lines, fill=PALE_TEAL, edge=TEAL):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.06)
    for k, line in enumerate(lines):
        para(tf, line, 10.5, color=INK, first=(k == 0), space_after=2)
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                    Inches(0.05), Inches(h))
    accent.fill.solid()
    accent.fill.fore_color.rgb = edge
    accent.line.fill.background()
    return shape


def table(slide, x, y, w, h, header_row, rows, widths, highlight=(), base_rows=(),
          font=9.0):
    shape = slide.shapes.add_table(len(rows) + 1, len(header_row), Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    tbl = shape.table
    total = sum(widths)
    for k, weight in enumerate(widths):
        tbl.columns[k].width = Emu(int(Inches(w) * weight / total))
    for c, label in enumerate(header_row):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0xE3, 0xEB, 0xF0)
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.02)
        cell.margin_bottom = Inches(0.02)
        tf = cell.text_frame
        tf.word_wrap = True
        para(tf, label, font - 0.7, bold=True, color=MUTED, first=True, space_after=0,
             align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            if (r - 1) in highlight:
                cell.fill.fore_color.rgb = PALE_TEAL
            elif (r - 1) in base_rows:
                cell.fill.fore_color.rgb = RGBColor(0xF7, 0xF9, 0xFB)
            else:
                cell.fill.fore_color.rgb = WHITE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.01)
            cell.margin_bottom = Inches(0.01)
            tf = cell.text_frame
            tf.word_wrap = True
            para(tf, str(value), font,
                 bold=(r - 1) in highlight or (r - 1) in base_rows,
                 color=NAVY if (r - 1) in highlight else MUTED if (r - 1) in base_rows else INK,
                 first=True, space_after=0,
                 align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    return tbl


def facts(slide, items, y=1.45, h=0.95):
    gap = 0.14
    wid = (BODY_W - gap * (len(items) - 1)) / len(items)
    for k, (big, small) in enumerate(items):
        x = MARGIN + k * (wid + gap)
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                       Inches(wid), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = WASH
        shape.line.color.rgb = BORDER
        shape.adjustments[0] = 0.08
        tf = shape.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.12)
        tf.margin_top = Inches(0.08)
        para(tf, big, 20, bold=True, color=NAVY, first=True, space_after=1)
        para(tf, small, 8.8, color=MUTED, space_after=0, line_spacing=1.0)


def build(path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    blank = prs.slide_layouts[6]

    # ---------------- 1 · TITLE ----------------
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    ring = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(10.1), Inches(-1.6), Inches(5.0),
                              Inches(5.0))
    ring.fill.background()
    ring.line.color.rgb = RGBColor(0x1F, 0x4A, 0x52)
    ring.line.width = Pt(1.2)

    tf = textbox(s, 0.9, 0.85, 9.0, 0.3)
    para(tf, "B.TECH END-SEMESTER MAJOR PROJECT", 11, bold=True,
         color=RGBColor(0x6E, 0xE7, 0xDA), first=True, space_after=0)
    tf = textbox(s, 0.9, 1.25, 10.6, 1.9)
    para(tf, "Depression Severity Prediction", 40, bold=True, color=WHITE, first=True,
         space_after=0, line_spacing=1.0)
    para(tf, "from Speech Signals", 40, bold=True, color=WHITE, space_after=0,
         line_spacing=1.0)
    tf = textbox(s, 0.9, 3.05, 9.4, 0.9)
    para(tf, "Estimating a PHQ-8 depression-severity score (0–24) from a single speech "
             "recording using 209 inspectable acoustic features and participant-grouped "
             "machine-learning evaluation.", 14, color=RGBColor(0xC7, 0xDB, 0xE6),
         first=True, space_after=0, line_spacing=1.2)

    team = [
        ("TEAM", "Sampreeth B · BL.SC.U4CSE24104"),
        ("", "Charan B · BL.SC.U4CSE24105"),
        ("", "Surya Suhaas D · BL.SC.U4CSE24111"),
        ("GUIDE", "Bharath K.P"),
        ("DEPARTMENT", "CSE B"),
        ("INSTITUTION", "Amrita Vishwa Vidyapeetham"),
        ("TOOLS", "Python · librosa · scikit-learn"),
        ("DELIVERY", "CLI · Streamlit · Render web service"),
    ]
    for k, (label, value) in enumerate(team):
        col, row = k % 4, k // 4
        x = 0.9 + col * 3.0
        y = 4.15 + row * 0.62
        tf = textbox(s, x, y, 2.85, 0.22)
        if label:
            para(tf, label, 8, bold=True, color=RGBColor(0x7F, 0xA3, 0xB8), first=True,
                 space_after=1)
        else:
            para(tf, " ", 8, first=True, space_after=1)
        para(tf, value, 11, color=RGBColor(0xCF, 0xE0, 0xEA), space_after=0)

    tf = textbox(s, 0.9, 6.62, 11.6, 0.5)
    para(tf, "Research / education prototype — estimates, not diagnoses.", 11, bold=True,
         color=RGBColor(0x6E, 0xE7, 0xDA), first=True, space_after=1)
    para(tf, "Not a medical device. Never use this output as the basis for a clinical "
             "decision.", 9.5, color=RGBColor(0x9F, 0xC0, 0xD2), space_after=0)

    # ---------------- 2 · OUTLINE ----------------
    s = prs.slides.add_slide(blank)
    header(s, "Outline", "What this presentation covers", "02")
    items = ["Abstract", "Introduction", "Literature review", "Objectives",
             "Dataset description", "Methodology — block diagram",
             "Results and discussion", "Conclusion", "References"]
    for k, item in enumerate(items):
        col, row = k % 2, k // 2
        x = MARGIN + col * 6.1
        y = 1.55 + row * 0.72
        tf = textbox(s, x, y, 5.6, 0.3)
        para(tf, f"0{k + 1}", 10, bold=True, color=TEAL, first=True, space_after=0)
        tf = textbox(s, x + 0.42, y - 0.02, 5.1, 0.34)
        para(tf, item, 14, color=NAVY, first=True, space_after=0)
        line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.42),
                                  Inches(5.6), Inches(0.008))
        line.fill.solid()
        line.fill.fore_color.rgb = BORDER
        line.line.fill.background()
    band(s, MARGIN, 5.55, BODY_W, 0.62,
         ["Core of the talk: Methodology (how the pipeline works) and Results "
          "(what the numbers actually support)."])
    footer(s, 2)

    # ---------------- 3 · ABSTRACT ----------------
    s = prs.slides.add_slide(blank)
    header(s, "Abstract", "Problem, approach, result", "03")
    gap = 0.2
    wid = (BODY_W - 2 * gap) / 3
    card(s, MARGIN, 1.5, wid, 2.15, "Problem", [
        "Depression is widespread and under-detected. Clinical screeners such as the PHQ-8 "
        "are reliable but need a questionnaire. Speech is cheap to record, and prior work "
        "reports measurable acoustic correlates: pitch, pauses, voice quality, spectral shape."
    ])
    card(s, MARGIN + wid + gap, 1.5, wid, 2.15, "Approach", [
        "Raw recording → audio validation → 209 named acoustic features → model comparison "
        "under participant-grouped nested CV → one held-out evaluation → three delivery "
        "surfaces sharing the same code and model."
    ])
    card(s, MARGIN + 2 * (wid + gap), 1.5, wid, 2.15, "Result (honest)", [
        "On 51 training sessions the selected ElasticNet reached CV MAE 3.60 against a 4.40 "
        "mean baseline, better in 5/5 folds. On the 6-session held-out set it scored 6.61 vs "
        "6.46 for the baseline — too small to confirm generalisation."
    ])
    band(s, MARGIN, 3.95, 5.95, 0.95, [
        "Contribution. A reproducible pipeline with inspectable features, disciplined "
        "evaluation (grouped folds, held-out test, mandatory baseline) and honest limits."])
    band(s, MARGIN + 6.18, 3.95, 5.95, 0.95, [
        "Scope. 57 labelled DAIC-WOZ sessions, one population, English clinical interviews. "
        "The output is an estimate, never a diagnosis."],
         fill=RGBColor(0xFD, 0xF4, 0xE8), edge=WARN)
    footer(s, 3)

    # ---------------- 4 · INTRODUCTION ----------------
    s = prs.slides.add_slide(blank)
    header(s, "Introduction", "Why speech, and what exactly is predicted", "04")
    tf = textbox(s, MARGIN, 1.5, 7.4, 0.3)
    para(tf, "WHY SPEECH?", 9.5, bold=True, color=TEAL, first=True, space_after=4)
    tf = textbox(s, MARGIN, 1.8, 7.4, 1.55)
    for k, line in enumerate([
        "Non-invasive, cheap to record, and rich in paralinguistic information.",
        "Research reports acoustic correlates of depression: flatter pitch, more and longer "
        "pauses, slower speech, voice-quality change, altered spectral energy.",
        "If robust, a short recording could act as a screening aid — never a replacement for "
        "a clinician.",
    ]):
        para(tf, line, 11.5, first=(k == 0), space_after=5, bullet="•")
    tf = textbox(s, MARGIN, 3.55, 7.4, 0.3)
    para(tf, "WHAT WE PREDICT", 9.5, bold=True, color=TEAL, first=True, space_after=4)
    tf = textbox(s, MARGIN, 3.85, 7.4, 1.2)
    for k, line in enumerate([
        "PHQ-8 total score, 0–24 (8 items × 0–3); higher = greater symptom burden.",
        "Two framings: regression (the score) and screening (PHQ-8 ≥ 10).",
    ]):
        para(tf, line, 11.5, first=(k == 0), space_after=5, bullet="•")
    card(s, 8.35, 1.5, 4.38, 3.55, "Non-diagnostic stance", [
        "Voice reflects many confounds, and a questionnaire score is not a clinical assessment:",
        "•  age, sex, language",
        "•  fatigue and health that day",
        "•  microphone, distance, room acoustics",
        "•  who else is speaking in the recording",
        "The model is a feasibility probe. Its value is the pipeline and honest evaluation, "
        "not any single number.",
    ])
    footer(s, 4)

    # ---------------- 5 · LITERATURE ----------------
    s = prs.slides.add_slide(blank)
    header(s, "Literature review", "What is established, and where this work sits", "05")
    gap = 0.22
    wid = (BODY_W - gap) / 2
    card(s, MARGIN, 1.45, wid, 2.4, "Acoustic correlates of depression", [
        "•  Reduced pitch variation and narrower range",
        "•  Slower speech, more and longer pauses",
        "•  Altered voice quality (breathiness, jitter/shimmer)",
        "•  Changed spectral shape and energy distribution",
        "Group-level tendencies in studies, not guarantees for an individual.",
    ])
    card(s, MARGIN + wid + gap, 1.45, wid, 2.4, "Benchmark: DAIC-WOZ / AVEC", [
        "•  Shared corpus of clinical-style interviews with PHQ-8/PHQ-9 labels and official splits",
        "•  Multiple rows per participant are possible, so a random split leaks the same person",
        "•  Official train/dev/test partitions make results comparable across groups",
    ])
    card(s, MARGIN, 4.0, wid, 2.45, "Typical modelling approaches", [
        "•  Handcrafted acoustic features + classical regressors/classifiers",
        "•  Learned representations from spectrograms and transformers",
        "•  Multimodal systems (audio + text + visual) with larger data",
        "Performance is modest and strongly dataset-dependent.",
    ])
    card(s, MARGIN + wid + gap, 4.0, wid, 2.45, "Where this project fits", [
        "•  Handcrafted-feature regression on DAIC-WOZ",
        "•  Emphasis on evaluation discipline: grouped folds, a real held-out set, a mandatory "
        "mean baseline",
        "•  Regression and screening metrics reported together",
        "•  No emotion claim — tone is described acoustically only",
    ])
    footer(s, 5)

    # ---------------- 6 · OBJECTIVES ----------------
    s = prs.slides.add_slide(blank)
    header(s, "Objectives", "What the project set out to do", "06")
    objectives = [
        "Build a reproducible speech → PHQ-8 pipeline from raw WAV to severity estimate.",
        "Extract an inspectable, fixed 209-feature set — not a black-box embedding.",
        "Compare models fairly under one participant-grouped CV.",
        "Select by CV, then evaluate once on a held-out partition.",
        "Always compare against the mean-prediction baseline.",
        "Report both regression (MAE, RMSE, R², r) and screening (accuracy, balanced accuracy, "
        "F1, ROC-AUC) metrics.",
        "Deliver three consistent surfaces — CLI, Streamlit, serverless app — from one model.",
        "Add a descriptive vocal-tone layer that characterises acoustics without claiming emotion.",
        "Document dataset size, metrics and limitations honestly enough to defend in a viva.",
    ]
    tf = textbox(s, MARGIN, 1.5, 7.9, 4.9)
    for k, line in enumerate(objectives):
        para(tf, f"{k + 1}.  {line}", 11, first=(k == 0), space_after=7, line_spacing=1.05)
    card(s, 8.75, 1.5, 3.98, 2.7, "We explicitly do NOT claim", [
        "•  That the model diagnoses depression.",
        "•  That emotion or inner state can be read from these features.",
        "•  That results on 57 sessions generalise to a clinical population.",
    ], title_color=WARN, fill=RGBColor(0xFD, 0xF7, 0xEE))
    footer(s, 6)

    # ---------------- 7 · DATASET ----------------
    s = prs.slides.add_slide(blank)
    header(s, "Dataset description", "DAIC-WOZ: what we used and how it is split", "07")
    facts(s, [
        ("57", "labelled interview sessions used (distinct participants)"),
        ("51 / 6", "train sessions / held-out dev sessions (official partitions)"),
        ("8.04", "mean PHQ-8 (sd 5.78, range 0–23)"),
        ("22", "sessions at or above the screening threshold (≥ 10)"),
    ])
    tf = textbox(s, MARGIN, 2.62, 7.5, 0.3)
    para(tf, "WHAT A SESSION PROVIDES", 9.5, bold=True, color=TEAL, first=True, space_after=4)
    tf = textbox(s, MARGIN, 2.9, 7.5, 1.3)
    for k, line in enumerate([
        "One interview audio recording (16 kHz) containing both speakers.",
        "A PHQ-8 total score used as the regression target.",
        "An official split label: train, dev or test.",
    ]):
        para(tf, line, 11, first=(k == 0), space_after=4, bullet="•")
    tf = textbox(s, MARGIN, 4.2, 7.5, 0.3)
    para(tf, "DATA HANDLING", 9.5, bold=True, color=TEAL, first=True, space_after=4)
    tf = textbox(s, MARGIN, 4.48, 7.5, 1.9)
    for k, line in enumerate([
        "One feature row per labelled session, aligned to that session's own score.",
        "Label columns are excluded from the feature matrix; the leak check passes.",
        "Feature cache is fingerprinted to the exact extractor + config, so reruns reproduce.",
        "Corpus access requires the DAIC-WOZ data-use agreement; audio is not shipped.",
    ]):
        para(tf, line, 11, first=(k == 0), space_after=4, bullet="•")
    card(s, 8.4, 2.62, 4.33, 3.75, "Why participant-grouped splits", [
        "A session may appear more than once across timepoints or modalities. A random split "
        "would let the same person sit in training and validation.",
        "We use GroupKFold by participant plus the official partitions, and check the split "
        "report for overlap and duplicate participants.",
        "Leakage check: participant_overlap = {}",
    ])
    footer(s, 7)

    # ---------------- 8 · METHODOLOGY ----------------
    s = prs.slides.add_slide(blank)
    header(s, "Methodology", "Proposed pipeline — block diagram", "08")
    steps = [
        ("01", "Audio validation", "Decode, mono, 16 kHz, trim silence; reject bad clips."),
        ("02", "Feature extraction", "209 named features: MFCCs + deltas, spectral, energy, pitch, pauses."),
        ("03", "Integrity checks", "Label ↔ audio alignment, no leakage, fingerprinted cache."),
        ("04", "Grouped splitting", "Official train/dev; GroupKFold by participant."),
        ("05", "Model selection", "Six candidates, one protocol; lowest nested CV MAE wins."),
        ("06", "Held-out evaluation", "One pass: regression + screening vs baseline."),
        ("07", "Serving", "CLI, Streamlit, serverless + descriptive tone block."),
    ]
    gap = 0.12
    wid = (BODY_W - 6 * gap) / 7
    for k, (num, name, text) in enumerate(steps):
        x = MARGIN + k * (wid + gap)
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.45),
                                   Inches(wid), Inches(2.05))
        shape.fill.solid()
        shape.fill.fore_color.rgb = WHITE
        shape.line.color.rgb = BORDER
        shape.adjustments[0] = 0.08
        top = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.45),
                                 Inches(wid), Inches(0.05))
        top.fill.solid()
        top.fill.fore_color.rgb = TEAL
        top.line.fill.background()
        tf = shape.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.09)
        tf.margin_right = Inches(0.07)
        tf.margin_top = Inches(0.12)
        para(tf, num, 9, bold=True, color=TEAL, first=True, space_after=1)
        para(tf, name, 9.5, bold=True, color=NAVY, space_after=2, line_spacing=1.0)
        para(tf, text, 8.2, color=INK, space_after=0, line_spacing=1.0)
        if k < 6:
            arrow = s.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x + wid - 0.02),
                                       Inches(2.35), Inches(0.16), Inches(0.2))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = TEAL_LIGHT
            arrow.line.fill.background()

    band(s, MARGIN, 3.68, 5.95, 1.05, [
        "Models compared under one protocol: mean baseline · Ridge · ElasticNet · Random "
        "Forest · two feature-selected linear variants. Imputation and scaling sit inside each "
        "pipeline; tuning uses GridSearchCV over GroupKFold."], fill=WASH, edge=NAVY_2)
    band(s, MARGIN + 6.18, 3.68, 5.95, 1.05, [
        "Feature families (209): 20 MFCCs × 6 stats = 120 · 20 deltas × 2 stats = 40 · RMS, "
        "ZCR, centroid, bandwidth, rolloff, flatness × 6 = 36 · pitch + voiced ratio = 7 · "
        "voice activity = 6."], fill=WASH, edge=NAVY_2)

    mech = [
        ("Grouped folds", "No participant appears in both training and validation in any fold."),
        ("One held-out evaluation", "The dev sessions are touched once, after selection — never during tuning."),
        ("Mandatory baseline", "Every number is shown beside the mean predictor; a model that cannot beat it is not useful."),
    ]
    wid = (BODY_W - 2 * gap) / 3
    for k, (name, text) in enumerate(mech):
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                   Inches(MARGIN + k * (wid + gap)), Inches(4.92),
                                   Inches(wid), Inches(1.35))
        shape.fill.solid()
        shape.fill.fore_color.rgb = PALE_TEAL
        shape.line.color.rgb = RGBColor(0xB9, 0xCF, 0xC8)
        shape.line.dash_style = MSO_LINE.DASH
        tf = shape.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.14)
        tf.margin_top = Inches(0.1)
        para(tf, name, 11, bold=True, color=RGBColor(0x0B, 0x5F, 0x57), first=True,
             space_after=3)
        para(tf, text, 9.8, color=INK, space_after=0, line_spacing=1.05)
    footer(s, 8)

    # ---------------- 9 · RESULTS ----------------
    s = prs.slides.add_slide(blank)
    header(s, "Results and discussion", "What the model actually achieved", "09")
    tf = textbox(s, MARGIN, 1.36, 5.9, 0.25)
    para(tf, "MODEL SELECTION — 5-FOLD GROUPED NESTED CV, 51 SESSIONS (MAE)", 8.3,
         bold=True, color=MUTED, first=True, space_after=0)
    table(s, MARGIN, 1.62, 5.9, 2.1,
          ["Model", "CV MAE", "Refit"],
          [["ElasticNet — selected", "3.597", "3.512"],
           ["Ridge", "3.704", "3.700"],
           ["ElasticNet + feature selection", "3.802", "3.721"],
           ["Random Forest", "3.867", "3.792"],
           ["Ridge + feature selection", "3.912", "3.757"],
           ["Mean baseline", "4.399", "4.399"]],
          [2.6, 1.0, 1.0], highlight=(0,), base_rows=(5,), font=9)

    tf = textbox(s, MARGIN, 3.92, 5.9, 0.25)
    para(tf, "SECOND EXPERIMENT — NESTED CV SEARCH, SAME 57 SESSIONS", 8.3, bold=True,
         color=MUTED, first=True, space_after=0)
    table(s, MARGIN, 4.18, 5.9, 1.55,
          ["Model", "MAE ± sd", "ΔMAE", "AUC ≥10"],
          [["ElasticNet + top-25", "4.004 ± 0.844", "−0.672", "0.753"],
           ["Ridge + top-25", "4.051 ± 0.932", "−0.625", "0.760"],
           ["ElasticNet", "4.295 ± 0.686", "−0.380", "0.679"],
           ["Mean baseline", "4.676 ± 0.546", "0.000", "0.465"]],
          [2.1, 1.35, 0.9, 0.9], highlight=(0,), base_rows=(3,), font=8.6)
    tf = textbox(s, MARGIN, 5.82, 5.9, 0.3)
    para(tf, "Wilcoxon signed-rank p = 0.062 — with five folds not significant at 0.05.", 8.2,
         color=MUTED, first=True, space_after=0)

    tf = textbox(s, 6.85, 1.36, 5.88, 0.25)
    para(tf, "HELD-OUT — 6 DEV SESSIONS NEVER SEEN IN TRAINING", 8.3, bold=True,
         color=MUTED, first=True, space_after=0)
    table(s, 6.85, 1.62, 5.88, 2.35,
          ["Metric", "ElasticNet", "Baseline"],
          [["MAE ↓", "6.611", "6.464"],
           ["RMSE ↓", "8.978", "8.288"],
           ["R² ↑", "−0.543", "−0.315"],
           ["Pearson r", "−0.527", "0.000"],
           ["Screening accuracy @10", "0.500", "—"],
           ["Balanced accuracy", "0.500", "—"],
           ["F1 / ROC-AUC", "0.000 / n.a.", "—"]],
          [2.4, 1.2, 1.1], font=8.8)

    demo = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.85), Inches(4.08),
                              Inches(5.88), Inches(0.62))
    demo.fill.solid()
    demo.fill.fore_color.rgb = NAVY
    demo.line.fill.background()
    tf = demo.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.16)
    para(tf, "PHQ-8 ≈ 10.94 — Moderate band (10–14) on a real session clip",
         10.5, bold=True, color=WHITE, first=True, space_after=1)
    para(tf, "shown with the model's typical held-out error of ± 6.61 PHQ-8 points",
         8.8, color=RGBColor(0xB7, 0xCF, 0xDD), space_after=0)

    band(s, 6.85, 4.86, 5.88, 0.95, [
        "Read honestly: CV beats the mean in 5/5 folds, but the 6-session holdout is too small "
        "to confirm it and slightly favoured the baseline. Both are reported."],
         fill=RGBColor(0xFD, 0xF4, 0xE8), edge=WARN)

    tf = textbox(s, MARGIN, 6.2, BODY_W, 0.7)
    para(tf, "METRICS USED", 8.3, bold=True, color=TEAL, first=True, space_after=2)
    para(tf, "MAE — mean absolute error in PHQ-8 points, lower is better  ·  RMSE — penalises "
             "large misses  ·  R² — variance explained, negative = worse than the mean  ·  "
             "Pearson r — predicted vs true correlation  ·  Accuracy — share correct at ≥10  ·  "
             "Balanced accuracy — mean of sensitivity and specificity, 0.5 = chance  ·  F1 — "
             "precision/recall balance at the cut-off  ·  ROC-AUC — ranking quality, 0.5 = chance",
         8.2, color=INK, space_after=0, line_spacing=1.15)
    footer(s, 9)

    # ---------------- 10 · CONCLUSION ----------------
    s = prs.slides.add_slide(blank)
    header(s, "Conclusion", "What was built, found and deliberately avoided", "10")
    gap = 0.2
    wid = (BODY_W - gap) / 2
    card(s, MARGIN, 1.45, wid, 1.85, "What we delivered", [
        "•  Raw WAV → 209 named features → grouped CV → held-out evaluation",
        "•  Three consistent surfaces: CLI, Streamlit app, serverless web app",
        "•  Descriptive vocal-tone block, explicitly not an emotion detector",
    ])
    card(s, MARGIN + wid + gap, 1.45, wid, 1.85, "What we found", [
        "•  A modest but real signal: CV MAE 3.60 vs 4.40, better in all 5 folds",
        "•  The 6-session holdout (6.61 vs 6.46) is too small to confirm generalisation",
        "•  Regularised linear models suit this small, feature-rich, noisy dataset",
    ])
    card(s, MARGIN, 3.45, wid, 1.8, "What we avoided", [
        "•  No diagnosis claim and no clinical framing",
        "•  No emotion inference — no validated model existed to stand behind",
        "•  No pretending the labelled set was larger than 57 sessions",
    ])
    card(s, MARGIN + wid + gap, 3.45, wid, 1.8, "Future work", [
        "•  Larger labelled audio and speaker-separated tracks",
        "•  Confound control: age, sex, language, device",
        "•  Multimodal input (audio + transcript) and external validation",
    ])
    take = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MARGIN), Inches(5.45),
                              Inches(BODY_W), Inches(0.95))
    take.fill.solid()
    take.fill.fore_color.rgb = NAVY
    take.line.fill.background()
    tf = take.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.2)
    para(tf, "Takeaway. This is a feasibility prototype with disciplined evaluation — not a "
             "clinical instrument. Its value is the reproducible pipeline, the baseline-anchored "
             "reporting, and a clear statement of where the results stand.",
         10.5, color=WHITE, first=True, space_after=0)
    footer(s, 10)

    # ---------------- 11 · REFERENCES ----------------
    s = prs.slides.add_slide(blank)
    header(s, "References", "Sources for the corpus, target and features", "11")
    refs = [
        "Gratch, J., et al. The Distress Analysis Interview Corpus of human and computer "
        "interviews (DAIC-WOZ). LREC; AVEC 2017 Depression Challenge corpus and official "
        "train/dev/test partitions. Data use governed by the USC ICT data-use agreement.",
        "Kroenke, K., Spitzer, R. L., & Williams, J. B. W. The PHQ-8: validity of a brief "
        "depression severity measure. Journal of General Internal Medicine, 2001. Scoring "
        "0–24; ≥ 10 commonly used as a screening threshold.",
        "Kroenke, K., Spitzer, R. L., & Williams, J. B. W. The PHQ-9: validity of a brief "
        "depression severity measure. Journal of General Internal Medicine, 2001 — cited for "
        "threshold context.",
        "Cummins, N., et al. A review of depression and suicide risk assessment using speech "
        "analysis. Speech Communication, 2015 — reduced pitch variability, altered pause and "
        "articulation patterns, voice-quality change.",
        "Davis, S., & Mermelstein, P. Comparison of parametric representations for monosyllabic "
        "word recognition (MFCCs). IEEE Transactions on Acoustics, Speech, and Signal "
        "Processing, 1980.",
        "Eyben, F., et al. The Geneva Minimalistic Acoustic Parameter Set (eGeMAPS) for voice "
        "research and affective computing. IEEE Transactions on Affective Computing, 2016.",
        "Pedregosa, F., et al. Scikit-learn: machine learning in Python. JMLR, 2011 — "
        "GroupKFold, cross-validation and regression metrics used here.",
        "McFee, B., et al. librosa: audio and music signal analysis in Python. SciPy, 2015 — "
        "feature extraction and resampling.",
    ]
    tf = textbox(s, MARGIN, 1.42, BODY_W, 4.9)
    for k, ref in enumerate(refs):
        para(tf, f"{k + 1}.  {ref}", 9.8, first=(k == 0), space_after=7, line_spacing=1.08)
    band(s, MARGIN, 6.32, BODY_W, 0.55, [
        "Verify authors, years and page numbers against your department's citation format "
        "before submission; cite the corpus with its data-use agreement."])
    footer(s, 11)

    path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(path))
    print(f"wrote {path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build(root / "deck" / "depression_speech_deck.pptx")
