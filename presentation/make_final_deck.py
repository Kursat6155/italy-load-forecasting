"""Final presentation for the oral exam (21 Dec 2026).

Builds presentation/final_presentation.pptx from the figures in figures/ and
presentation/figs/. Every number on the slides comes from results/*.csv or
DECISIONS.md; every figure slide says which notebook produced it.
"""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
PFIG = ROOT / "presentation" / "figs"
OUT = ROOT / "presentation" / "final_presentation.pptx"

NAVY = RGBColor(0x1F, 0x2A, 0x44)
ACCENT = RGBColor(0x0B, 0x6E, 0x4F)   # grid green
AMBER = RGBColor(0xC9, 0x7B, 0x12)
GREY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xF1, 0xF4, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W = 13.333
state = {"n": 0}


def text(slide, x, y, w, h, content, size=18, bold=False, color=NAVY,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """content: str or list of str / (str, dict) paragraphs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    items = content if isinstance(content, list) else [content]
    for i, item in enumerate(items):
        opts = {}
        if isinstance(item, tuple):
            item, opts = item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opts.get("align", align)
        p.space_after = Pt(opts.get("after", 6))
        r = p.add_run()
        r.text = item
        f = r.font
        f.name = FONT
        f.size = Pt(opts.get("size", size))
        f.bold = opts.get("bold", bold)
        f.color.rgb = opts.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=17):
    return text(slide, x, y, w, h, [("•  " + s, {}) if not isinstance(s, tuple)
                                    else ("•  " + s[0], s[1]) for s in items], size=size)


def box(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    return s


def pic(slide, path, x, y, maxw, maxh):
    w, h = Image.open(path).size
    scale = min(maxw / w, maxh / h)
    pw, ph = w * scale, h * scale
    slide.shapes.add_picture(str(path), Inches(x + (maxw - pw) / 2),
                             Inches(y + (maxh - ph) / 2), Inches(pw), Inches(ph))


def table(slide, x, y, w, rows, colw, size=14, rowh=0.42, bold_rows=()):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                               Inches(w), Inches(rowh * len(rows))).table
    for j, cw in enumerate(colw):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = str(val)
            c.margin_left = c.margin_right = Inches(0.08)
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 else WHITE)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.name = FONT
                    r.font.size = Pt(size)
                    r.font.bold = i == 0 or i in bold_rows
                    r.font.color.rgb = WHITE if i == 0 else NAVY
    return t


def slide(title, lecture=None, source=None, notes=None):
    state["n"] += 1
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.35, 10.2, 0.8, title, size=30, bold=True)
    s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.65), Inches(1.15),
                           Inches(2.2), Inches(1.15)).line.color.rgb = ACCENT
    if lecture:
        tag = box(s, 10.6, 0.45, 2.2, 0.45, fill=ACCENT)
        tf = tag.text_frame
        tf.text = lecture
        r = tf.paragraphs[0].runs[0]
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(13), True, WHITE
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    if source:
        text(s, 0.6, 6.95, 10.5, 0.35, "Source: " + source, size=11, color=GREY)
    text(s, 11.9, 6.95, 0.9, 0.35, str(state["n"]), size=11, color=GREY,
         align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


# 1 Cover ---------------------------------------------------------------
state["n"] += 1
s = prs.slides.add_slide(BLANK)
box(s, 0, 0, 4.6, 7.5, fill=NAVY, shape=MSO_SHAPE.RECTANGLE)
text(s, 0.5, 0.6, 3.7, 1.0, "FINAL PROJECT", size=16, bold=True, color=WHITE)
text(s, 0.5, 4.8, 3.8, 2.4, ["Strategic Program", "University of Genoa", "Prof. Francesco Bellotti",
                             "Monday, 21 December 2026"], size=16, color=WHITE)
text(s, 5.1, 1.5, 7.8, 2.2, "Forecasting tomorrow's electricity demand in Italy",
     size=40, bold=True)
text(s, 5.1, 3.55, 7.8, 1.2, "Day-ahead, hour-by-hour load forecasting with "
     "baselines, Ridge, RNNs, CNNs and attention: built step by step on the "
     "course lectures", size=19, color=GREY)
text(s, 5.1, 5.4, 7.8, 1.0, ["Kursat Deniz", ("Student", {"size": 16, "bold": False, "color": GREY})],
     size=22, bold=True)
s.notes_slide.notes_text_frame.text = (
    "Opening: I am an electrical engineer, I want to work in the energy sector and my thesis "
    "will be on electricity generation. So for this project I chose a problem every grid "
    "operator solves every day: how much electricity will Italy need tomorrow, hour by hour?")

# 2 Contents: the journey ---------------------------------------------
s = slide("The route of this talk", notes=(
    "Each station is one notebook and one lecture. I follow the same order as the course: "
    "first define the problem and the data, then protect the evaluation, then start simple "
    "and only add complexity if validation says it helps. The test set is opened once, at the end."))
stops = [
    ("1", "The problem", "Why day-ahead load?", "L1"),
    ("2", "The data", "What the series tells us", "L1"),
    ("3", "Honest split", "No leakage, frozen test", "L2"),
    ("4", "Baselines + Ridge", "The bar to beat", "L3"),
    ("5", "RNN / CNN / Attention", "Do deep models help?", "L4–L6"),
    ("6", "Final test", "Opened once", "L2"),
    ("7", "Live demo + lessons", "What I learned", ""),
]
y0 = 3.05
s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(1.2), Inches(y0 + 0.45),
                       Inches(12.2), Inches(y0 + 0.45)).line.color.rgb = GREY
step = 11.0 / 6
for i, (num, head, sub, lec) in enumerate(stops):
    cx = 1.2 + i * step
    c = box(s, cx - 0.45, y0, 0.9, 0.9, fill=ACCENT if i not in (5,) else AMBER,
            shape=MSO_SHAPE.OVAL)
    c.text_frame.text = num
    r = c.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(24), True, WHITE, FONT
    c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    text(s, cx - 0.9, y0 + 1.05, 1.8, 0.9, head, size=15, bold=True, align=PP_ALIGN.CENTER)
    text(s, cx - 0.9, y0 + 1.75, 1.8, 0.8, sub, size=12, color=GREY, align=PP_ALIGN.CENTER)
    if lec:
        text(s, cx - 0.9, y0 - 0.6, 1.8, 0.4, "Lecture " + lec.replace("L", ""),
             size=12, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
text(s, 0.6, 1.45, 12, 0.9, "One rule for the whole project: every model must beat a simple "
     "baseline on validation before it earns a place in the final test.", size=18, color=GREY)

# 3 Why this problem ----------------------------------------------------
s = slide("Why this problem: the grid must balance every hour", "Lecture 1", notes=(
    "Electricity cannot be stored cheaply at grid scale, so generation is scheduled the day "
    "before in the day-ahead market. Forecast errors cost money (reserves, imbalance). "
    "Terna, the Italian TSO, publishes its own day-ahead forecast: that is my external "
    "benchmark, never an input."))
bullets(s, 0.6, 1.5, 6.3, 5, [
    "Supply and demand must match in real time; storage is still limited",
    "Generation is committed the day before → the forecast is needed at 00:00 for all 24 hours of day D",
    "Errors mean reserves and imbalance costs, and with more solar and wind the margin gets tighter",
    "My background: electrical engineering; thesis on electricity generation; interest in hydrogen and energy systems",
    "Benchmark: Terna's own day-ahead forecast (used only for comparison)",
])
pic(s, FIG / "01_full_series.png", 7.1, 1.6, 5.8, 3.0)
text(s, 7.1, 4.7, 5.8, 1.2, "Italian hourly load 2015–2020: daily, weekly and yearly cycles, "
     "and the 2020 lockdown drop at the end.", size=13, color=GREY)
text(s, 0.6, 6.95, 10.5, 0.35, "Source: notebooks/01_problem_formulation.ipynb → figures/01_full_series.png",
     size=11, color=GREY)

# 4 Tools ------------------------------------------------------------------
s = slide("Tools and why I chose each one", notes=(
    "I kept the same stack as the course labs so every step can be compared with what we did "
    "in class. Keras 3 runs on the PyTorch backend on CPU: the Apple GPU (MPS) backend failed "
    "on this machine, so I forced CPU with KERAS_TORCH_DEVICE=cpu. Everything runs locally."))
tools = [
    ("Python 3.14 + JupyterLab", "Notebooks 01–08, one per step", "Same format as the course labs; each result is reproducible cell by cell"),
    ("pandas / NumPy", "Loading, time zones, windows", "Europe/Rome time and DST days need careful indexing"),
    ("scikit-learn", "Ridge, scaler, TimeSeriesSplit", "Strong linear baseline; time-ordered CV for alpha"),
    ("Keras 3 (PyTorch backend)", "LSTM, GRU, CNN/TCN, attention", "Same API as the labs; standard layers only; CPU"),
    ("matplotlib", "All 19 figures", "Every figure is saved by the notebook that computes it"),
    ("Git + GitHub", "Version history, decision log", "DECISIONS.md: 34 decisions with the reason for each"),
]
for i, (name, what, why) in enumerate(tools):
    col, row = i % 3, i // 3
    x, y = 0.6 + col * 4.15, 1.55 + row * 2.6
    box(s, x, y, 3.95, 2.4)
    box(s, x, y, 0.12, 2.4, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
    text(s, x + 0.25, y + 0.15, 3.6, 0.5, name, size=17, bold=True)
    text(s, x + 0.25, y + 0.7, 3.6, 0.6, what, size=14, color=ACCENT, bold=True)
    text(s, x + 0.25, y + 1.2, 3.6, 1.1, why, size=13, color=GREY)
text(s, 0.6, 6.85, 12, 0.4, "Data: Open Power System Data (OPSD) time-series package, original source Terna · "
     "50,398 hourly rows, 2015–2020", size=12, color=GREY)

# 5 Problem formulation ----------------------------------------------------
s = slide("Formulating the task: one window in, 24 hours out", "Lecture 1", notes=(
    "This is the supervised framing from Lecture 1. Origin is midnight of day D. I look back "
    "168 hours (one week) and predict 24 values at once: direct multi-output, no recursion, "
    "so errors do not accumulate. 2,081 usable days. Variables are split by what is known at "
    "the origin: past-observed (load, solar, wind) versus known-future (calendar)."))
box(s, 0.6, 1.6, 7.4, 1.5, fill=LIGHT)
box(s, 0.75, 1.85, 4.9, 1.0, fill=NAVY)
text(s, 0.75, 1.85, 4.9, 1.0, "Lookback L = 168 h (days D-7 … D-1)", size=17, bold=True,
     color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
box(s, 5.8, 1.85, 2.0, 1.0, fill=AMBER)
text(s, 5.8, 1.85, 2.0, 1.0, "H = 24 h (day D)", size=17, bold=True, color=WHITE,
     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, 5.2, 3.1, 1.4, 0.4, "▲ origin 00:00", size=12, color=GREY)
table(s, 0.6, 3.75, 7.4, [
    ["Element", "Choice"],
    ["Input tensor X", "[2081, 168, 1]"],
    ["Target Y", "[2081, 24]: direct multi-output"],
    ["Past-observed", "load, solar, wind"],
    ["Known-future", "calendar (hour, weekday, holiday…)"],
    ["Benchmark only", "Terna day-ahead forecast"],
], [2.4, 5.0], size=14)
bullets(s, 8.4, 1.6, 4.5, 5, [
    "Why 168 h? The ACF peaks at lag 24 (0.79) and lag 168 (0.90): one full week contains both cycles",
    "Why direct 24 outputs? No error feedback across hours, one model for the whole day",
    "Why local time? Demand follows people's clocks; the 11 DST days (23 h or 25 h) are skipped as targets",
], size=16)

# 6 Data patterns --------------------------------------------------------
s = slide("What the data tells us before any model", "Lecture 1",
          "notebooks/01_problem_formulation.ipynb → figures/02, 03", notes=(
    "Working days have two peaks, morning and evening; weekends are lower. The daily shape "
    "changes with the season: winter evening peak from lighting, summer midday peak from "
    "air conditioning. This is why calendar features matter."))
pic(s, FIG / "02_typical_week_profile.png", 0.5, 1.5, 6.3, 2.6)
pic(s, FIG / "03_monthly_daily_profiles.png", 6.9, 1.5, 6.0, 2.8)
bullets(s, 0.6, 4.6, 12, 2.2, [
    "Strong daily cycle (two peaks on working days) and weekly cycle (weekends lower)",
    "Shape depends on season: winter evening peak vs summer air-conditioning midday peak",
    "→ calendar variables are known in advance and should be fed to the models",
], size=16)

# 7 Anomalies -------------------------------------------------------------
s = slide("Holidays, August and COVID: where history misleads", "Lecture 1",
          "notebooks/01_problem_formulation.ipynb → figures/04, 05", notes=(
    "Holidays and mid-August look like Sundays; a model that only copies last week fails on "
    "them. The spring 2020 lockdown is a regime shift: the past is no longer a good guide. "
    "I decided before modelling to report the lockdown period separately in the test."))
pic(s, FIG / "04_holiday_august_profiles.png", 0.5, 1.5, 6.1, 3.0)
pic(s, FIG / "05_covid_lockdown_vs_2019.png", 6.8, 1.5, 6.1, 3.0)
bullets(s, 0.6, 4.8, 12, 2, [
    "Holidays and Ferragosto behave like Sundays → holiday flag in the calendar features",
    "Lockdown 9 March – 3 May 2020: demand fell far below 2019 → reported as a separate regime",
], size=16)

# 8 ACF -------------------------------------------------------------------
s = slide("Autocorrelation fixes the lookback", "Lecture 1",
          "notebooks/01_problem_formulation.ipynb → figures/06_acf_400_lags.png", notes=(
    "The autocorrelation function shows how similar the series is to itself shifted by k "
    "hours. Peaks at 24 and 168 mean yesterday and the same hour last week are the most "
    "informative. This justifies L = 168 and the weekly seasonal-naive baseline."))
pic(s, FIG / "06_acf_400_lags.png", 0.5, 1.5, 8.2, 3.6)
box(s, 9.0, 1.7, 3.8, 1.4, fill=LIGHT)
text(s, 9.15, 1.8, 3.5, 1.2, ["lag 24 h", ("ACF = 0.787", {"size": 26, "bold": True, "color": ACCENT})], size=15)
box(s, 9.0, 3.3, 3.8, 1.4, fill=LIGHT)
text(s, 9.15, 3.4, 3.5, 1.2, ["lag 168 h", ("ACF = 0.897", {"size": 26, "bold": True, "color": ACCENT})], size=15)
bullets(s, 0.6, 5.35, 12, 1.5, [
    "The same hour last week is more similar than the same hour yesterday",
    "→ lookback of one week, and 'copy last week' as the first serious baseline",
], size=16)

# 9 Split -----------------------------------------------------------------
s = slide("An honest split: time order, no leakage", "Lecture 2",
          "notebooks/02_split_and_leakage.ipynb → figures/07_split_timeline.png", notes=(
    "Lecture 2: never shuffle time series. I split by target day. Windows overlap by 86% "
    "((168-24)/168), so neighbouring samples are not independent, but zero hours of training "
    "input touch a validation or test target. The scaler is fitted on train only. The test "
    "protocol was written down before any model existed."))
pic(s, FIG / "07_split_timeline.png", 0.5, 1.45, 12.3, 2.5)
table(s, 0.6, 4.1, 6.4, [
    ["Partition", "Target days", "Days"],
    ["Train", "2015-01-09 → 2018-12-31", "1,445"],
    ["Validation", "2019", "363"],
    ["Test", "2020-01-01 → 2020-09-30", "273"],
], [1.6, 3.4, 1.4], size=14)
bullets(s, 7.3, 4.0, 5.6, 2.9, [
    "Shared hours between train inputs and val/test targets: 0",
    "Scaler fitted on train only (mean 33,166 MW, std 7,525 MW)",
    "Test protocol frozen before modelling; test scored once",
], size=15)

# 9b Features from code ------------------------------------------------------
s = slide("83 causal features, as the code builds them", "Lecture 3",
          "src/features.py (used by notebooks/03_baselines_and_features.ipynb)", notes=(
    "If asked how the features are made, I can open src/features.py. Every feature is computed "
    "only from the 168-hour input window or from the calendar of the target day, which is "
    "known in advance. No load from day D is ever used. feature_source_positions lets me "
    "check, for any feature, exactly which input hours it reads."))
cards = [
    ("_as_window_matrix", "Input check", "Accepts [n,168] or [n,168,1]; one channel; rejects NaN/inf"),
    ("build_lag_features", "48 lags", "24 hours of D-1 and the same 24 clock hours of D-7"),
    ("build_daily_summary_features", "22 daily summaries", "Mean, min, max of each of the 7 days, plus mean of the last 3 h"),
    ("build_calendar_features", "13 calendar", "7 weekday flags, 3 holiday flags, month sin/cos, Italian bridge-day flag"),
    ("feature_source_positions", "Audit", "Maps every feature to the input hours it reads → proves causality"),
]
for i, (fn, head, desc) in enumerate(cards):
    y = 1.5 + i * 1.02
    box(s, 0.6, y, 12.2, 0.9)
    box(s, 0.6, y, 0.12, 0.9, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
    text(s, 0.85, y + 0.08, 4.3, 0.75, fn + "()", size=15, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 5.2, y + 0.08, 2.4, 0.75, head, size=15, bold=True, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 7.6, y + 0.08, 5.1, 0.75, desc, size=13, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.55, 12.2, 0.4, "48 lags + 22 daily summaries + 13 calendar = 83 features · no target-day load is ever used",
     size=14, bold=True, color=NAVY)

# 10 Baselines & Ridge ---------------------------------------------------
s = slide("Baselines first, then a strong linear model", "Lecture 3",
          "notebooks/03_baselines_and_features.ipynb → results/, figures/08", notes=(
    "Lecture 3: a baseline ladder. Weekly seasonal naive copies day D-7. Ridge uses 83 causal "
    "features: 48 lags, 13 calendar, 22 daily summaries, all computed only from data before "
    "the origin. Alpha 5.34 chosen by TimeSeriesSplit inside the training years only. Ridge "
    "cuts the error by more than half."))
table(s, 0.6, 1.6, 6.0, [
    ["Model (validation 2019)", "MAE [MW]"],
    ["Weekly seasonal naive", "2,105.5"],
    ["Ridge, 83 causal features", "798.4"],
    ["Terna (reference)", "752.5"],
], [4.0, 2.0], size=15, rowh=0.5)
bullets(s, 0.6, 3.9, 6.0, 3, [
    "Features: 48 lags + 13 calendar + 22 daily summaries",
    "α = 5.34 from TimeSeriesSplit inside train",
    "Ridge is the bar every neural model must beat",
], size=15)
pic(s, FIG / "08_mae_by_hour.png", 6.9, 1.5, 6.0, 4.0)
text(s, 6.9, 5.6, 6.0, 1.0, "Error by hour of day: mornings, when demand ramps up, are the hardest.",
     size=13, color=GREY)

# 11 RNN ------------------------------------------------------------------
s = slide("Recurrent networks: GRU with calendar fusion", "Lecture 4",
          "notebooks/04_recurrent_models.ipynb → figures/10, 11", notes=(
    "Lecture 4: LSTM and GRU keep a memory state through the 168 hours. The GRU reads the "
    "load history; the target day's calendar features are joined to its final state before "
    "a dense layer produces 24 outputs. Early stopping uses an inner validation, the last 20% "
    "of train (2018), so 2019 validation stays clean. Three seeds (11, 22, 33): I report "
    "mean ± std because one run is not evidence. 24 runs took 87 minutes on CPU."))
pic(s, FIG / "10_rnn_learning_curves.png", 0.5, 1.5, 6.2, 3.3)
pic(s, FIG / "11_mae_by_hour_rnn.png", 6.8, 1.5, 6.1, 3.3)
bullets(s, 0.6, 5.0, 12.2, 1.9, [
    "Best: GRU, 64 units + calendar → validation MAE 689.6 ± 13.2 MW (3 seeds), better than Ridge (798.4)",
    "Early stopping on the last 20% of train (2018); standard Keras LSTM/GRU layers",
], size=16)
text(s, 0.6, 6.35, 12.2, 0.5, "168×1 load → GRU(64) → concat 13 calendar → Dense(32, ReLU) → Dense(24) · 16,152 parameters · Adam, MSE",
     size=14, bold=True, color=ACCENT)

# 12 CNN ------------------------------------------------------------------
s = slide("Causal dilated CNN: how far back can it see?", "Lecture 5",
          "notebooks/05_convolutional_models.ipynb → figures/13, 12", notes=(
    "Lecture 5: causal convolutions never look into the future; dilation doubles the reach "
    "at each layer. Receptive field RF = 1 + sum of (K-1)·d. I chose the dilations so the "
    "receptive field covers the full 168-hour window. Result: 753 MW, better than Ridge, "
    "worse than GRU."))
pic(s, FIG / "13_cnn_receptive_field.png", 0.5, 1.5, 7.2, 3.1)
box(s, 8.0, 1.6, 4.8, 1.3, fill=LIGHT)
text(s, 8.0, 1.6, 4.8, 1.3, "RF = 1 + Σ (K − 1) · d", size=26, bold=True, color=ACCENT,
     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
bullets(s, 8.0, 3.1, 4.9, 3, [
    "Causal padding: output at t sees only ≤ t",
    "Kernel 2, dilations 1, 2, 4 … 128 → RF = 256 h ≥ 168 h",
    "Best TCN (k = 2): 753.3 ± 17.7 MW",
], size=15)
pic(s, FIG / "12_mae_by_hour_cnn.png", 0.5, 4.7, 4.8, 2.2)

# 13 Attention ------------------------------------------------------------
s = slide("Attention: patches instead of single hours", "Lecture 6",
          "notebooks/06_attention_models.ipynb → figures/14_attention_weights.png", notes=(
    "Lecture 6: self-attention compares every position with every other. With 168 hourly "
    "tokens that is 168² = 28,224 scores per head. Cutting the week into 7 daily patches "
    "(PatchTST idea) gives 7² = 49 scores, and each token is a whole day. The weights show "
    "the model attends most to the most recent days and to the same weekday."))
pic(s, FIG / "14_attention_weights.png", 0.5, 1.5, 12.3, 3.2)
box(s, 0.6, 5.0, 3.8, 1.6, fill=LIGHT)
text(s, 0.7, 5.05, 3.6, 1.5, ["168 hourly tokens", ("28,224 scores/head", {"size": 22, "bold": True, "color": GREY})], size=14)
box(s, 4.6, 5.0, 3.8, 1.6, fill=LIGHT)
text(s, 4.7, 5.05, 3.6, 1.5, ["7 daily patches", ("49 scores/head", {"size": 22, "bold": True, "color": ACCENT})], size=14)
text(s, 8.7, 5.0, 4.2, 1.7, "Patch Transformer: 699.9 ± 23.1 MW, close to the GRU but not better",
     size=16, bold=True)

# 14 Leaderboard ----------------------------------------------------------
s = slide("Validation leaderboard: which model goes to the test?", "Lectures 3–6",
          "results/*.csv → presentation/figs/validation_best_by_family.png; figures/16 (notebook 06)",
          notes=("Only validation was used to choose. GRU wins and has the lowest seed spread. "
                 "Differences under ~50–70 MW are within run-to-run noise (decision 22), so "
                 "GRU vs Transformer is close; I picked GRU for lower error and lower variance."))
pic(s, PFIG / "validation_best_by_family.png", 0.5, 1.5, 6.3, 4.4)
table(s, 7.0, 1.6, 5.8, [
    ["Model", "Val MAE [MW]"],
    ["Seasonal naive", "2,105.5"],
    ["Ridge", "798.4"],
    ["TCN k=2", "753.3 ± 17.7"],
    ["Terna (reference)", "752.5"],
    ["Patch Transformer", "699.9 ± 23.1"],
    ["GRU + calendar", "689.6 ± 13.2"],
], [3.3, 2.5], size=15, rowh=0.48, bold_rows=(6,))
text(s, 7.0, 5.2, 5.8, 1.4, "Chosen for the test: GRU + calendar (lowest error, lowest spread). "
     "Run-to-run noise is about 50–70 MW, so small gaps are not meaningful.", size=14, color=GREY)

# 15 Intervals -------------------------------------------------------------
s = slide("How sure is the forecast? 80% prediction intervals", "Lecture 6",
          "notebooks/06_attention_models.ipynb → figures/15_prediction_intervals.png", notes=(
    "A point forecast is not enough for a grid operator, who must size reserves. I built "
    "empirical intervals from validation residual quantiles per hour: 80% nominal, 79.64% "
    "observed coverage, so the intervals are well calibrated."))
pic(s, FIG / "15_prediction_intervals.png", 0.5, 1.5, 12.3, 3.6)
box(s, 0.6, 5.35, 5.2, 1.3, fill=LIGHT)
text(s, 0.7, 5.4, 5.0, 1.2, ["Nominal 80% → observed", ("79.64% coverage", {"size": 26, "bold": True, "color": ACCENT})], size=15)
text(s, 6.2, 5.35, 6.6, 1.4, ["Operators size reserves from the uncertainty, not from the point forecast alone.",
     ("Caution: coverage says nothing about width; a very wide band also covers 80%.", {"size": 14, "color": GREY})], size=16)

# 16 Final test -------------------------------------------------------------
s = slide("Final test 2020: opened once", "Lecture 2",
          "notebooks/07_final_test.ipynb (SCORE_TEST run once) → results/, presentation/figs/test_mae_by_regime.png",
          notes=("Models were refitted on train+validation and the test was scored a single "
                 "time. GRU beats Ridge clearly. Overall it does not beat Terna, but outside the "
                 "lockdown it does (689.5 vs 723.8). Inside the lockdown all history-based "
                 "models suffer; Terna adapts because it has operator information and weather."))
table(s, 0.6, 1.6, 7.0, [
    ["Test MAE [MW]", "Overall", "Lockdown", "Non-lockdown"],
    ["Seasonal naive", "1,993.5", "2,087.2", "1,969.8"],
    ["Ridge", "909.8", "1,817.0", "680.9"],
    ["GRU (3-seed mean)", "802.6 ± 55.8", "1,250.8", "689.5"],
    ["Terna (reference)", "719.8", "704.3", "723.8"],
], [2.5, 1.6, 1.4, 1.5], size=14, rowh=0.5, bold_rows=(3,))
pic(s, PFIG / "test_mae_by_regime.png", 7.9, 1.5, 5.0, 3.6)
bullets(s, 0.6, 4.4, 7.0, 2.4, [
    "GRU beats Ridge by ~107 MW overall",
    "Outside the lockdown the GRU beats Terna: 689.5 vs 723.8",
    "Inside the lockdown the past stops being a good guide",
    "Secondary: 3-seed GRU ensemble 732.7 MW",
], size=15)

# 17 Lockdown -----------------------------------------------------------------
s = slide("Why the lockdown breaks history-based models", "Lecture 2",
          "notebooks/07_final_test.ipynb → figures/19_test_lockdown_week.png, 18", notes=(
    "During the lockdown, the last week no longer describes the next day: a regime shift. "
    "My models only see past load and the calendar; Terna also knows weather and operational "
    "information. This is a limitation, and the obvious next step."))
pic(s, FIG / "19_test_lockdown_week.png", 0.5, 1.5, 6.4, 4.0)
pic(s, FIG / "18_test_mae_by_month.png", 7.0, 1.5, 5.9, 3.0)
text(s, 7.0, 4.7, 5.9, 2.0, "March–April 2020 carry most of the error. The model was trained on "
     "years where demand never fell like this.", size=15)

# 18 Live demo -----------------------------------------------------------------
s = slide("Live demo: change the input, watch the forecast", notes=(
    "Open notebooks/08_live_demo.ipynb in JupyterLab and Run All. Ridge is fitted on train "
    "only and cached; only 2019 validation days are offered; the 2020 test is never loaded. "
    "Try: last-day multiplier 1.10 → Ridge MAE 356 → 3,082 MW on 20 Nov 2019, seasonal naive "
    "unchanged at 628, because it reads only day D-7. Neural models are not retrained live: "
    "the RNN step took 87 minutes and the weights were not saved."))
box(s, 0.6, 1.6, 6.0, 4.9, fill=NAVY)
text(s, 0.9, 1.8, 5.5, 4.6, [
    ("notebooks/08_live_demo.ipynb", {"bold": True, "size": 18, "color": WHITE}),
    ("Sliders:", {"color": RGBColor(0xA7, 0xD8, 0xC2), "size": 15, "bold": True}),
    ("• target day (2019 validation)", {"color": WHITE}),
    ("• last-day load × 0.80 … 1.20", {"color": WHITE}),
    ("• lookback 24 / 72 / 168 h", {"color": WHITE}),
    ("• evening-peak (17–21 h) multiplier", {"color": WHITE}),
    ("Terminal version:", {"color": RGBColor(0xA7, 0xD8, 0xC2), "size": 15, "bold": True}),
    ("python scripts/live_demo.py --scale-last-day 1.10", {"color": WHITE, "size": 14}),
], size=16)
table(s, 7.0, 1.6, 5.8, [
    ["20 Nov 2019, MAE [MW]", "Original", "Last day +10%"],
    ["Seasonal naive", "628.3", "628.3"],
    ["Ridge", "356.1", "3,082.2"],
], [2.6, 1.5, 1.7], size=14, rowh=0.5)
text(s, 7.0, 3.4, 5.8, 3, ["What it shows:",
     ("Ridge follows yesterday almost one-to-one: it relies on the D-1 lags.", {"bold": False}),
     ("Seasonal naive does not move: it only reads day D-7.", {"bold": False}),
     ("The test set is never touched by the demo.", {"bold": False, "color": ACCENT})],
     size=16, bold=True)

# 19 Lecture map --------------------------------------------------------------
s = slide("Where each lecture lives in the project", notes=(
    "Detailed slide-by-slide references are in the annotated companion document "
    "(report/annotated_deck.pdf)."))
table(s, 0.6, 1.5, 12.2, [
    ["Lecture", "Concept from class", "Where I used it", "Notebook / output"],
    ["1  Problem formulation", "Windows, horizon, variable classes, ACF", "L = 168, H = 24, direct output, DST handling", "01 · figs 01–06"],
    ["2  Split & leakage", "Chronological split, scaler on train, frozen test", "Split by target day, 0 shared hours, test once", "02, 07 · fig 07"],
    ["3  Baselines & features", "Naive ladder, causal features, Ridge, TimeSeriesSplit", "83 features, α by time CV", "03 · figs 08–09"],
    ["4  Recurrent NNs", "LSTM / GRU, early stopping, seeds", "GRU + calendar, inner validation, 3 seeds", "04 · figs 10–11"],
    ["5  CNNs", "Causal, dilated convolution, receptive field", "TCN covering 168 h", "05 · figs 12–13"],
    ["6  Attention", "Self-attention, Transformer, patches", "Patch Transformer, 49 vs 28,224 scores", "06 · figs 14–16"],
], [2.6, 3.6, 3.7, 2.3], size=13, rowh=0.62)
text(s, 0.6, 6.2, 12, 0.6, "Every decision and its reason is logged in DECISIONS.md (34 entries).",
     size=14, color=GREY)

# 20 Lessons ------------------------------------------------------------------
s = slide("What I learned, and what I would do next", notes=(
    "Limitations I state myself: no weather input; Terna's exact issue time is not in the "
    "dataset (decision 17); run-to-run noise of 50–70 MW (decision 22); the lockdown regime "
    "shift. Next steps: temperature forecasts as known-future inputs, a regime indicator, "
    "and probabilistic training."))
box(s, 0.6, 1.5, 5.9, 5.2, fill=LIGHT)
text(s, 0.85, 1.6, 5.5, 0.5, "Lessons", size=20, bold=True, color=ACCENT)
bullets(s, 0.85, 2.2, 5.5, 4.4, [
    "A good split matters more than a fancy model",
    "Simple baselines set an honest bar: Ridge was hard to beat",
    "Several seeds: one run is not evidence",
    "Test once, report what happens, including the bad part",
], size=16)
box(s, 6.8, 1.5, 6.0, 5.2, fill=LIGHT)
text(s, 7.05, 1.6, 5.6, 0.5, "Limits → next steps", size=20, bold=True, color=AMBER)
bullets(s, 7.05, 2.2, 5.6, 4.4, [
    "No weather input → add temperature forecasts as known-future variables",
    "Regime shifts (lockdown) → a regime indicator or online re-training",
    "Terna issue time not documented in the data → comparison is indicative",
    "Link to my thesis: same pipeline for solar and wind generation forecasting",
], size=16)

# 20b Takeaways ------------------------------------------------------------
s = slide("The engineering conclusion in five steps")
steps5 = [("Formulate", "Origin, available information, lookback and horizon first"),
          ("Evaluate honestly", "Chronological split, train-only preprocessing, test once"),
          ("Baseline first", "Ridge is a serious bar; deep learning must earn its complexity"),
          ("Compare architectures", "GRU best on validation; TCN and patch attention close behind"),
          ("Report reality", "GRU beats Ridge, not Terna overall; the lockdown shows the limit")]
for i, (h, d) in enumerate(steps5):
    x = 0.6 + i * 2.48
    c = box(s, x, 1.7, 2.3, 4.6, fill=LIGHT)
    n = box(s, x + 0.75, 1.95, 0.8, 0.8, fill=AMBER if i == 4 else ACCENT, shape=MSO_SHAPE.OVAL)
    n.text_frame.text = str(i + 1)
    r = n.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(22), True, WHITE, FONT
    n.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    text(s, x + 0.1, 3.0, 2.1, 0.8, h, size=18, bold=True, align=PP_ALIGN.CENTER)
    text(s, x + 0.15, 3.9, 2.0, 2.3, d, size=14, color=GREY, align=PP_ALIGN.CENTER)

# 21 Close ----------------------------------------------------------------------
state["n"] += 1
s = prs.slides.add_slide(BLANK)
box(s, 0, 0, 13.333, 7.5, fill=NAVY, shape=MSO_SHAPE.RECTANGLE)
text(s, 0.9, 2.2, 11.5, 1.2, "Thank you. Questions?", size=44, bold=True, color=WHITE)
text(s, 0.9, 3.6, 11.5, 2.0, ["Kursat Deniz",
     ("Code, notebooks and decision log: github.com/Kursat6155/italy-load-forecasting",
      {"size": 16, "color": RGBColor(0xA7, 0xD8, 0xC2)})], size=20, color=WHITE)

# 22 Appendix ---------------------------------------------------------------
s = slide("Appendix: quick answers for likely questions", notes="Backup slide, for the Q&A only.")
table(s, 0.6, 1.45, 12.2, [
    ["Question", "Short answer"],
    ["Why 168 hours?", "ACF(168) = 0.897 > ACF(24) = 0.787; one week holds the daily and weekly cycles"],
    ["Why fit the scaler on train only?", "Validation/test statistics must not shape preprocessing (leakage)"],
    ["What are the 83 features?", "48 lags + 22 daily summaries + 13 calendar, all known at 00:00 of day D"],
    ["Why calendar fusion in the GRU?", "The daily shape depends on weekday, holidays and season, known in advance"],
    ["Why dilation in the CNN?", "Receptive field 256 h with few layers, without recurrence"],
    ["Why patches in attention?", "7 daily tokens: 49 scores instead of 28,224, and each token is a day"],
    ["Why three seeds?", "Run-to-run noise is 50–70 MW; one run is not evidence"],
    ["Why not beat Terna?", "Terna uses weather and operator information; the lockdown is a regime shift"],
    ["Why not retrain the GRU live?", "87 minutes on CPU; the demo refits Ridge in under a second instead"],
], [3.6, 8.6], size=13, rowh=0.52)

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
