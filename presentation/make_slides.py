#!/usr/bin/env python3
"""Build the oral-exam slide deck (presentation/sunum.pptx).

Generates summary figures in presentation/figs/ from results/*.csv, then
assembles a 16:9 deck with python-pptx and speaker notes, and finally
verifies the saved file (slide count, titles, word counts, bounds, text fit).

Run:  .venv/bin/python presentation/make_slides.py
"""
from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
FIGDIR = HERE / "figs"
OUT_PPTX = HERE / "sunum.pptx"

# ---------------------------------------------------------------------------
# Numbers copied from results/*.csv, DECISIONS.md, README.md, report/report.html
# ---------------------------------------------------------------------------
FONT = "Helvetica"
BLUE = RGBColor(0x1B, 0x36, 0x5D)
BLUE_HEX = "#1B365D"
GREY = RGBColor(0x59, 0x59, 0x59)
GREY_DARK = RGBColor(0x33, 0x33, 0x33)
MIDGREY = RGBColor(0x80, 0x80, 0x80)
LIGHTGREY = RGBColor(0xD0, 0xD0, 0xD0)
RULE = RGBColor(0xC9, 0xC9, 0xC9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE_BLUE = RGBColor(0xE8, 0xEE, 0xF6)
PALE_GREY = RGBColor(0xF2, 0xF2, 0xF2)
GREY_DARK_HEX = "#333333"
GREY_HEX = "#595959"
MIDGREY_HEX = "#8C8C8C"
LIGHTGREY_HEX = "#D0D0D0"
PALE_HEX = "#D9D9D9"

SW, SH = 13.333, 7.5  # slide size, inches
ML = 0.65  # left margin
CW = 12.033  # content width
TITLE_Y = 0.30
RULE_Y = 1.13
TITLE_SIZE = 27

# constants quoted in slide text (sources in comments)
N_ROWS = 50_398  # README.md: 50,398 rows
SPAN = "2015-2020"  # README.md
JULY_MEAN = 37_309.0  # report.html section 2: monthly mean 37,309.0 MW in July
HOLIDAY_PCT = -0.2818  # report.html section 2: -28.18% other public holidays
ACF_24, ACF_168 = 0.7872, 0.8969  # report.html section 2
SCALER_MEAN, SCALER_STD = 33_165.9, 7_525.1  # DECISIONS.md 9
N_TRAIN, N_VAL, N_TEST = 1445, 363, 273  # DECISIONS.md 7
LOCK_DAYS, NONLOCK_DAYS = 55, 218  # DECISIONS.md 33
INNER_VAL_DAYS = 289  # DECISIONS.md 18
N_SAMPLES = 2081  # DECISIONS.md 6
PARAMS_GRU, PARAMS_TCN, PARAMS_TRF = 16_152, 16_920, 11_832  # DECISIONS.md 19, 23, 26
RF_TCN = 256  # DECISIONS.md 23
SCORES_RAW, SCORES_PATCH = 28_224, 49  # DECISIONS.md 26 (168^2 vs 7^2)


def mw(x: float) -> str:
    """Format MW to one decimal with thousands separator."""
    return f"{x:,.1f}"


def pct(x: float) -> str:
    """Format a percentage value (already in percent units) to two decimals."""
    return f"{x:.2f}%"


def read_csv(name: str) -> list[dict]:
    with open(RESULTS / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


val3 = {r["model"]: r for r in read_csv("validation_step3.csv")}
val4 = {r["model"]: r for r in read_csv("validation_step4.csv")}
val5 = {r["model"]: r for r in read_csv("validation_step5.csv")}
val6 = {r["model"]: r for r in read_csv("validation_step6.csv")}
test = {(r["model"], r["period"]): r for r in read_csv("test_results.csv")}


def V(step: dict, key: str, col: str = "MAE_MW") -> float:
    return float(step[key][col])


# validation numbers used repeatedly (all read from CSV)
SN_VAL = V(val3, "seasonal_naive_weekly")
SN_VAL_RMSE = V(val3, "seasonal_naive_weekly", "RMSE_MW")
RIDGE_VAL = V(val3, "ridge_lags_calendar_daily")
RIDGE_VAL_RMSE = V(val3, "ridge_lags_calendar_daily", "RMSE_MW")
TERNA_VAL = V(val3, "terna_day_ahead")
TERNA_VAL_RMSE = V(val3, "terna_day_ahead", "RMSE_MW")
GRU_VAL = V(val4, "gru_calendar_h64", "MAE_MW_mean")
GRU_VAL_STD = V(val4, "gru_calendar_h64", "MAE_MW_std")
CNN_VAL = V(val5, "tcn_k2_calendar", "MAE_MW_mean")
CNN_VAL_STD = V(val5, "tcn_k2_calendar", "MAE_MW_std")
TRF_VAL = V(val6, "patch_transformer_calendar", "MAE_MW_mean")
TRF_VAL_STD = V(val6, "patch_transformer_calendar", "MAE_MW_std")

# test numbers (all read from CSV)
def T(model: str, period: str, col: str = "MAE_MW") -> float:
    return float(test[(model, period)][col])


SN_T, RD_T, GRU_T, TE_T = "seasonal_naive_weekly", "ridge_lags_calendar_daily", "gru_calendar_h64_mean_of_seeds", "terna_day_ahead"


# ---------------------------------------------------------------------------
# Matplotlib figures (plain style, every font >= 14.5 pt at slide size)
# ---------------------------------------------------------------------------
def _mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 15,
            "axes.labelsize": 16.5,
            "axes.titlesize": 17,
            "xtick.labelsize": 15.5,
            "ytick.labelsize": 15.5,
            "legend.fontsize": 15.5,
            "axes.edgecolor": GREY_HEX,
            "axes.linewidth": 0.9,
            "axes.labelcolor": GREY_DARK_HEX,
            "xtick.color": GREY_DARK_HEX,
            "ytick.color": GREY_DARK_HEX,
            "text.color": GREY_DARK_HEX,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.unicode_minus": False,
        }
    )


def make_validation_chart() -> Path:
    """(1) Validation MAE of the best model per family, seed std error bars, Terna line."""
    rows = [
        ("Seasonal naive (D-7)", SN_VAL, 0.0, LIGHTGREY_HEX),
        ("Ridge (83 features)", RIDGE_VAL, 0.0, MIDGREY_HEX),
        ("CNN: TCN K=2", CNN_VAL, CNN_VAL_STD, BLUE_HEX),
        ("Transformer: patches", TRF_VAL, TRF_VAL_STD, BLUE_HEX),
        ("GRU: h64 + calendar", GRU_VAL, GRU_VAL_STD, BLUE_HEX),
    ]
    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    fig.subplots_adjust(left=0.235, right=0.985, top=0.965, bottom=0.155)
    ys = np.arange(len(rows))
    for y, (name, mae, std, color) in zip(ys, rows):
        ax.barh(y, mae, height=0.62, color=color, edgecolor="none", zorder=3)
        label = f"{mae:,.1f}" if std == 0 else f"{mae:,.1f} ± {std:,.1f}"
        if std > 0:
            ax.errorbar(mae, y, xerr=std, fmt="none", ecolor=GREY_DARK_HEX, elinewidth=1.6,
                        capsize=5, capthick=1.6, zorder=5)
        label_x = mae + std + 38
        if label_x < TERNA_VAL + 26:  # keep labels clear of the dashed Terna line
            label_x = TERNA_VAL + 26
        ax.text(label_x, y, label, va="center", ha="left", fontsize=16.5,
                color="#222222", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=17)
    ax.axvline(TERNA_VAL, color=GREY_HEX, ls="--", lw=1.8, zorder=2)
    ax.text(TERNA_VAL + 30, 4.58, f"Terna: {TERNA_VAL:,.1f} MW", fontsize=16, color=GREY_HEX,
            ha="left", va="center", zorder=7, bbox=dict(facecolor="white", edgecolor="none", pad=2.0))
    ax.set_xlim(0, 2520)
    ax.set_ylim(-0.58, 4.84)
    ax.set_xlabel("2019 validation MAE (MW), 363 days; neural bars: mean ± seed std (3 seeds)",
                  fontsize=16.5, labelpad=8)
    ax.tick_params(axis="x", labelsize=15.5)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color="#D9D9D9", lw=0.9)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    out = FIGDIR / "validation_best_by_family.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_test_chart() -> Path:
    """(2) Test MAE overall / lockdown / non-lockdown for seasonal naive, Ridge, GRU mean, Terna."""
    periods = [
        ("overall", "Overall\n273 days"),
        ("lockdown", "Lockdown\n55 days"),
        ("non_lockdown", "Non-lockdown\n218 days"),
    ]
    # (legend label, model key, face colour, edge colour, hatch)
    models = [
        ("Seasonal naive", SN_T, "#CFCFCF", "#CFCFCF", None),
        ("Ridge", RD_T, "#8C8C8C", "#8C8C8C", None),
        ("GRU mean ± seed std", GRU_T, BLUE_HEX, BLUE_HEX, None),
        ("Terna day-ahead", TE_T, "white", BLUE_HEX, None),
    ]
    fig, ax = plt.subplots(figsize=(12.0, 4.9))
    fig.subplots_adjust(left=0.105, right=0.99, top=0.86, bottom=0.155)
    width = 0.20
    offsets = [-0.345, -0.115, 0.115, 0.345]
    for gi, (period, _) in enumerate(periods):
        for mi, (label, key, fc, ec, hatch) in enumerate(models):
            mae = T(key, period)
            std = T(key, period, "MAE_MW_seed_std") if test[(key, period)]["MAE_MW_seed_std"] else 0.0
            xpos = gi + offsets[mi]
            ax.bar(xpos, mae, width=width, color=fc, edgecolor=ec, linewidth=1.9 if fc == "white" else 0.0,
                   zorder=3)
            if std > 0:
                ax.errorbar(xpos, mae, yerr=std, fmt="none", ecolor="#1F1F1F", elinewidth=1.6,
                            capsize=4.5, capthick=1.6, zorder=5)
            ax.text(xpos, mae + std + 34, f"{mae:,.1f}", ha="center", va="bottom", fontsize=15,
                    color="#222222", zorder=6)
    ax.set_xticks(range(len(periods)))
    ax.set_xticklabels([lab for _, lab in periods], fontsize=16)
    ax.set_ylabel("Test MAE (MW), 2020", fontsize=16.5, labelpad=6)
    ax.set_ylim(0, 2380)
    ax.set_yticks([0, 500, 1000, 1500, 2000])
    ax.tick_params(axis="y", labelsize=15.5)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.set_xlim(-0.52, 2.52)
    ax.grid(axis="y", color="#D9D9D9", lw=0.9)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=fc, edgecolor=ec, lw=1.9 if fc == "white" else 0.0)
               for _, _, fc, ec, _ in models]
    ax.legend(handles, [m[0] for m in models], loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=4,
              frameon=False, fontsize=15.5, handlelength=1.35, columnspacing=1.5, handletextpad=0.6)
    out = FIGDIR / "test_mae_by_regime.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _tw(text: str, size: float, bold: bool = False) -> float:
    """Approximate Helvetica text width in inches (used only for layout checks)."""
    try:
        idx = 1 if bold else 0
        fnt = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(round(size * 4)), index=idx)
        return fnt.getlength(text) / (4 * 72)
    except Exception:
        return len(text) * 0.5 * size / 72


def make_timeline_chart() -> Path:
    """(3) Simple timeline diagram of the chronological split with the lockdown band."""
    fig = plt.figure(figsize=(12.0, 2.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.5)
    ax.axis("off")
    x0, x1 = 0.15, 11.95
    d0, d1, d2, d3 = date(2015, 1, 9), date(2019, 1, 1), date(2020, 1, 1), date(2020, 10, 1)
    scale = (x1 - x0) / (d3 - d0).days

    def xd(d: date) -> float:
        return x0 + (d - d0).days * scale

    gap = 0.07
    y0, h = 1.03, 0.50
    train_x0, train_x1 = xd(d0), xd(d1) - gap / 2
    val_x0, val_x1 = xd(d1) + gap / 2, xd(d2) - gap / 2
    test_x0, test_x1 = xd(d2) + gap / 2, xd(d3)
    for xa, xb, fc, ec, lw in [
        (train_x0, train_x1, "#D9D9D9", "#BFBFBF", 1.2),
        (val_x0, val_x1, "#A6A6A6", "#8C8C8C", 1.2),
        (test_x0, test_x1, "white", BLUE_HEX, 2.4),
    ]:
        ax.add_patch(Rectangle((xa, y0), xb - xa, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))

    def label(x: float, l1: str, l2: str, ha: str = "center") -> None:
        ax.text(x, 2.22, l1, ha=ha, va="center", fontsize=17.5, fontweight="bold", color="#1F1F1F")
        ax.text(x, 1.84, l2, ha=ha, va="center", fontsize=15, color=GREY_HEX)

    train_c, val_c, test_c = (train_x0 + train_x1) / 2, (val_x0 + val_x1) / 2, (test_x0 + test_x1) / 2
    label(train_c, "Train 2015-2018", f"{N_TRAIN:,} target days")
    label(val_c, "Validation 2019", f"{N_VAL} target days")
    label(test_c, "Test 2020", f"{N_TEST} target days")
    lx0, lx1 = xd(date(2020, 3, 9)), xd(date(2020, 5, 4))
    ax.add_patch(Rectangle((lx0, y0), lx1 - lx0, h, facecolor=BLUE_HEX, edgecolor=BLUE_HEX, linewidth=0, zorder=3))
    xc = (lx0 + lx1) / 2
    ax.plot([xc, xc], [y0, 0.63], color=BLUE_HEX, lw=1.5, zorder=4)
    ax.text(x1, 0.40, "Lockdown band: 2020-03-09 to 2020-05-03 (55 days)", ha="right", va="center",
            fontsize=15, color=BLUE_HEX, zorder=5)
    # layout sanity: each label line must stay clear of its neighbours and the canvas edge
    for yline, size, bold, lines in [
        (2.22, 17.5, True, [(train_c, "Train 2015-2018"), (val_c, "Validation 2019"), (test_c, "Test 2020")]),
        (1.84, 15.0, False, [(train_c, f"{N_TRAIN:,} target days"), (val_c, f"{N_VAL} target days"),
                             (test_c, f"{N_TEST} target days")]),
    ]:
        prev_end = 0.0
        for xc_, txt in lines:
            wdt = _tw(txt, size, bold)
            assert xc_ - wdt / 2 > prev_end + 0.08, f"timeline label overlap: {txt}"
            assert xc_ + wdt / 2 < 12.0, f"timeline label leaves canvas: {txt}"
            assert xc_ - wdt / 2 > 0.0, f"timeline label leaves canvas: {txt}"
            prev_end = xc_ + wdt / 2
    out = FIGDIR / "split_timeline.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_pipeline_chart() -> Path:
    """(4) Pipeline diagram drawn with matplotlib boxes and arrows."""
    fig = plt.figure(figsize=(12.0, 4.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    W, H = 2.70, 1.55
    top_y, bot_y = 2.55, 0.20
    top_x = [0.10, 3.16, 6.22, 9.28]
    bot_x = [0.10, 4.65, 9.20]
    boxes = [
        ("Raw hourly data", f"{N_ROWS:,} rows, 2015-2020", top_x[0], top_y),
        ("Daily windows", "L = 168 h, H = 24 h", top_x[1], top_y),
        ("Chronological\nsplit", f"{N_TRAIN:,} / {N_VAL} / {N_TEST} days", top_x[2], top_y),
        ("Train-only\nscaling", f"train mean {mw(SCALER_MEAN)} MW", top_x[3], top_y),
        ("Models", "Ridge, GRU, TCN, patches", bot_x[0], bot_y),
        ("Validation\nselection", "frozen on 2019 (363 days)", bot_x[1], bot_y),
        ("One-time\ntest", "2020: scored once, frozen", bot_x[2], bot_y),
    ]
    for i, (main, sub, x, y) in enumerate(boxes):
        highlight = i == len(boxes) - 1
        ax.add_patch(Rectangle((x, y), W, H, facecolor=BLUE_HEX if highlight else "white",
                               edgecolor=BLUE_HEX, linewidth=1.8, zorder=2))
        cx, cy = x + W / 2, y + H / 2
        ax.text(cx, cy + 0.20, main, ha="center", va="center", fontsize=19.5, fontweight="bold",
                color="white" if highlight else BLUE_HEX, linespacing=1.15, zorder=3)
        ax.text(cx, cy - 0.40, sub, ha="center", va="center", fontsize=14.5,
                color="#E8EDF4" if highlight else GREY_HEX, zorder=3)

    def arrow(p1, p2) -> None:
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=17, lw=1.9,
                                     color=BLUE_HEX, shrinkA=0, shrinkB=0, zorder=4))

    yt, yb = top_y + H / 2, bot_y + H / 2
    for i in range(3):
        arrow((top_x[i] + W + 0.02, yt), (top_x[i + 1] - 0.03, yt))
    for i in range(2):
        arrow((bot_x[i] + W + 0.02, yb), (bot_x[i + 1] - 0.03, yb))
    ym = (bot_y + H + top_y) / 2
    p_start = (top_x[3] + W / 2, top_y - 0.01)
    p_end = (bot_x[0] + W / 2, bot_y + H + 0.03)
    verts = [p_start, (p_start[0], ym), (p_end[0], ym), p_end]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO]
    ax.add_patch(FancyArrowPatch(path=MplPath(verts, codes), arrowstyle="-|>", mutation_scale=17, lw=1.9,
                                 color=BLUE_HEX, shrinkA=0, shrinkB=0, zorder=4))
    # text must fit inside every box
    for main, sub, x, y in boxes:
        for line in main.split("\n"):
            assert _tw(line, 19.5, True) < W - 0.12, f"pipeline main overflow: {line}"
        assert _tw(sub, 14.5) < W - 0.12, f"pipeline sub overflow: {sub}"
    out = FIGDIR / "pipeline.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# PowerPoint helpers
# ---------------------------------------------------------------------------
def add_text(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=None, wrap=True):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = para.get("align", PP_ALIGN.LEFT)
        p.space_before = Pt(para.get("space_before", 0))
        p.space_after = Pt(para.get("space_after", 0))
        p.line_spacing = para.get("line_spacing", 1.0)
        runs = para.get("runs") or [(para["text"], {})]
        for text, fmt in runs:
            r = p.add_run()
            r.text = text
            f = r.font
            f.name = FONT
            f.size = Pt(fmt.get("size", para.get("size", 18)))
            f.bold = fmt.get("bold", para.get("bold", False))
            f.italic = fmt.get("italic", para.get("italic", False))
            f.color.rgb = fmt.get("color", para.get("color", GREY_DARK))
    return tb


def add_rect(slide, x, y, w, h, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_line(slide, x1, y1, x2, y2, color=RULE, width_pt=0.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width_pt)
    return c


def add_picture(slide, path: Path, x, y, w, h):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    return pic


def set_cell_bottom_border(cell, color_hex: str, width_pt: float) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for el in tcPr.findall(qn("a:lnB")):
        tcPr.remove(el)
    ln = etree.Element(qn("a:lnB"), w=str(int(round(width_pt * 12700))), cap="flat", cmpd="sng", algn="ctr")
    solid = etree.SubElement(ln, qn("a:solidFill"))
    etree.SubElement(solid, qn("a:srgbClr"), val=color_hex)
    etree.SubElement(ln, qn("a:prstDash"), val="solid")
    tcPr.insert(0, ln)


def add_table(slide, x, y, col_widths, row_heights, data, font_size=15.5, header_size=None,
              aligns=None, fills=None, bolds=None, colors=None, italic_rows=(), row_line="D9D9D9",
              last_row_line=None, header_color=WHITE):
    rows, cols = len(data), len(data[0])
    width, height = sum(col_widths), sum(row_heights)
    gf = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(width), Inches(height))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    tbl.first_row = False
    tbl.horz_banding = False
    tbl.vert_banding = False
    for el in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(el)
    sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # No Style, No Grid
    for j, w in enumerate(col_widths):
        tbl.columns[j].width = Inches(w)
    for i, h in enumerate(row_heights):
        tbl.rows[i].height = Inches(h)
    for i in range(rows):
        for j in range(cols):
            cell = tbl.cell(i, j)
            header = i == 0
            if header:
                fill = BLUE
            elif fills and fills[i] and fills[i][j] is not None:
                fill = fills[i][j]
            else:
                fill = WHITE
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
            cell.margin_left = Inches(0.09)
            cell.margin_right = Inches(0.09)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if not header:
                if i == rows - 1 and last_row_line:
                    set_cell_bottom_border(cell, last_row_line, 1.25)
                else:
                    set_cell_bottom_border(cell, row_line, 0.75)
            tf = cell.text_frame
            tf.word_wrap = True
            lines = str(data[i][j]).split("\n")
            for k, line in enumerate(lines):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = aligns[j] if aligns else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
                p.space_before = Pt(0)
                p.space_after = Pt(0)
                p.line_spacing = 1.0
                r = p.add_run()
                r.text = line
                f = r.font
                f.name = FONT
                f.size = Pt((header_size or font_size) if header else font_size)
                f.bold = header or bool(bolds and (i, j) in bolds)
                f.italic = (not header) and (i in italic_rows)
                f.color.rgb = header_color if header else (colors.get((i, j), GREY_DARK) if colors else GREY_DARK)
    return gf


PAGE = {"n": 0}


def add_slide(prs, title: str, page: bool = True):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_text(slide, ML, TITLE_Y, CW, 0.72, [{"text": title, "size": TITLE_SIZE, "bold": True, "color": BLUE}],
             anchor=MSO_ANCHOR.MIDDLE, name="Title", wrap=False)
    add_line(slide, ML, RULE_Y, SW - ML, RULE_Y, color=RULE, width_pt=0.9)
    if page:
        PAGE["n"] += 1
        tb = add_text(slide, SW - 1.05, 7.12, 0.40, 0.24,
                      [{"text": str(PAGE["n"]), "size": 10, "color": MIDGREY, "align": PP_ALIGN.RIGHT}],
                      name="SlideNumber")
    return slide


NOTES: list[tuple[str, str | None]] = []


def set_notes(slide, speech: str, demo: str | None = None) -> None:
    NOTES.append((speech, demo))
    tf = slide.notes_slide.notes_text_frame
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = speech
    r.font.name = FONT
    r.font.size = Pt(12)
    if demo:
        p2 = tf.add_paragraph()
        r1 = p2.add_run()
        r1.text = "LIVE DEMO: "
        r1.font.name = FONT
        r1.font.size = Pt(12)
        r1.font.bold = True
        r2 = p2.add_run()
        r2.text = demo
        r2.font.name = FONT
        r2.font.size = Pt(12)


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------
def slide_01_title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(slide, 0, 0, SW, 0.22, BLUE)
    add_text(slide, 0.90, 2.15, 11.7, 1.35, [
        {"text": "Day-ahead forecasting of Italian electricity demand:", "size": 32, "bold": True,
         "color": BLUE, "line_spacing": 1.08},
        {"text": "from baselines to attention", "size": 32, "bold": True, "color": BLUE, "line_spacing": 1.08},
    ], name="Title")
    add_rect(slide, 0.90, 3.78, 5.2, 0.035, RULE)
    add_text(slide, 0.90, 4.02, 10.0, 0.40,
             [{"text": "Time Series - Prof. Belotti - a.y. 2026/27", "size": 20, "color": GREY_DARK}])
    add_text(slide, 0.90, 4.54, 10.0, 0.40,
             [{"text": "Student: ____", "size": 20, "color": GREY}])
    set_notes(
        slide,
        "Good morning. In this project I forecast the hourly Italian electricity load for the next day. "
        "I am an electrical engineer and I want to work in the energy sector, so I chose data from the "
        "electricity system itself. My question is practical: standing at midnight at the end of day D minus "
        "one, how well can I predict the twenty-four hours of day D, and how do simple baselines compare "
        "with learned models? Terna's own day-ahead forecast is only my external reference.",
    )
    return slide


def slide_02_why(prs):
    slide = add_slide(prs, "Why this problem: day-ahead load matters to the TSO")
    add_rect(slide, ML, 2.28, 0.055, 2.12, BLUE)
    paras = [
        {"runs": [("Electrical engineer", {"bold": True, "color": BLUE, "size": 25}),
                  (", moving into energy", {"color": GREY_DARK, "size": 25})], "space_after": 24},
        {"runs": [("TSOs", {"bold": True, "color": BLUE, "size": 25}),
                  (" schedule generation day-ahead", {"color": GREY_DARK, "size": 25})], "space_after": 24},
        {"runs": [("Data: ", {"color": GREY_DARK, "size": 25}),
                  ("Terna via ENTSO-E", {"bold": True, "color": BLUE, "size": 25}),
                  (", packaged by OPSD", {"color": GREY_DARK, "size": 25})]},
    ]
    add_text(slide, ML + 0.30, 2.20, 11.4, 2.4, paras)
    set_notes(
        slide,
        "Why does this problem matter to me? My background is electrical engineering, and my goal is a "
        "career in the energy sector, ideally a thesis on electricity generation. In operations, a "
        "transmission system operator has to schedule generation and grid capacity a day ahead, so the "
        "day-ahead load forecast is a real operational input. I chose Italian national load published by "
        "Terna through ENTSO-E and packaged by Open Power System Data: it is public, long, and rich in "
        "calendar effects.",
    )
    return slide


def slide_03_data(prs):
    slide = add_slide(prs, "Five years of hourly Italian load, with no missing values")
    stats = [
        (ML + 0.02, 3.7, [("50,398", {"bold": True, "color": BLUE, "size": 30}),
                          (" hourly rows", {"color": GREY_DARK, "size": 19})]),
        (4.60, 4.1, [("2015-2020", {"bold": True, "color": BLUE, "size": 30}),
                     (", sample span", {"color": GREY_DARK, "size": 19})]),
        (8.85, 3.6, [("0", {"bold": True, "color": BLUE, "size": 30}),
                     (" missing load values", {"color": GREY_DARK, "size": 19})]),
    ]
    for x, w, runs in stats:
        add_text(slide, x, 1.30, w, 0.55, [{"runs": runs}], anchor=MSO_ANCHOR.MIDDLE)
    add_picture(slide, ROOT / "figures" / "01_full_series.png", 0.667, 2.10, 12.0, 12.0 * 600 / 1650)
    set_notes(
        slide,
        "This is the whole series: hourly Italian load from January 2015 to the end of September 2020. "
        "It has 50,398 rows, and the raw load column has no missing values. That matters, because every "
        "input window and every target I build is complete. You can already see the yearly cycle with "
        "summer and winter peaks, the weekly rhythm, and the sharp drop in spring 2020 during the lockdown. "
        "The only gap I introduce comes later, on purpose, when I drop the eleven daylight-saving days as "
        "target days.",
    )
    return slide


def slide_04_calendar(prs):
    slide = add_slide(prs, "Holidays cut load by 28.18%; July is the annual peak")
    add_picture(slide, ROOT / "figures" / "04_holiday_august_profiles.png", 0.60, 2.02, 8.95, 8.95 * 0.45)
    add_line(slide, 9.80, 2.02, 9.80, 6.05, color=RULE, width_pt=0.9)
    add_text(slide, 10.00, 2.10, 2.95, 0.62,
             [{"text": pct(HOLIDAY_PCT * 100), "size": 32, "bold": True, "color": BLUE}], anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 10.00, 2.78, 2.95, 0.75,
             [{"text": "holidays vs regular days", "size": 18, "color": GREY_DARK, "line_spacing": 1.05}])
    add_text(slide, 10.00, 4.10, 2.95, 0.58,
             [{"text": f"{mw(JULY_MEAN)} MW", "size": 28, "bold": True, "color": BLUE}], anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 10.00, 4.74, 2.95, 0.40,
             [{"text": "July mean load", "size": 18, "color": GREY_DARK}])
    set_notes(
        slide,
        "Calendar effects are the first thing that shapes my modelling. Holidays are the big exception: "
        "other public holidays average 23,957.6 megawatts, which is 28.18 percent below regular days, and "
        "Ferragosto falls by 27.70 percent. A normal day in August is only 3.64 percent lower, so August is "
        "not the problem by itself; specific holiday dates are. July has the highest monthly mean, "
        "37,309.0 megawatts, driven by cooling demand.",
    )
    return slide


def slide_05_acf(prs):
    slide = add_slide(prs, "A one-week window is justified by the ACF peak at 168 h")
    add_text(slide, ML + 0.02, 1.27, 5.8, 0.46,
             [{"runs": [("ACF at 24 h: ", {"size": 19, "color": GREY_DARK}),
                        (f"{ACF_24:.4f}", {"size": 24, "bold": True, "color": BLUE})]}], anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 6.35, 1.27, 5.8, 0.46,
             [{"runs": [("ACF at 168 h: ", {"size": 19, "color": GREY_DARK}),
                        (f"{ACF_168:.4f}", {"size": 24, "bold": True, "color": BLUE})]}], anchor=MSO_ANCHOR.MIDDLE)
    add_picture(slide, ROOT / "figures" / "06_acf_400_lags.png", 0.667, 1.95, 12.0, 12.0 * 600 / 1650)
    set_notes(
        slide,
        "Here is the autocorrelation up to lag four hundred hours. It oscillates with the day, and two "
        "peaks matter. Lag twenty-four is 0.7872, and lag one hundred sixty-eight is higher, 0.8969. Why is "
        "the weekly peak higher? Because one week repeats both the hour of the day and the weekday. So a "
        "lookback of 168 hours covers seven daily cycles and the weekly cycle, and it lets my models read "
        "day D minus one and day D minus seven in their correct positions.",
        demo="open notebooks/01_problem_formulation.ipynb, scroll to section 3 'Autocorrelation of load' "
             "and point at the 'ACF at selected lags' output (lag 24: 0.7872; lag 168: 0.8969).",
    )
    return slide


def slide_06_formulation(prs):
    slide = add_slide(prs, "One origin, 168 inputs, 24 outputs, 2,081 daily samples")
    add_rect(slide, ML, 1.62, 0.055, 1.95, BLUE)
    add_text(slide, ML + 0.28, 1.55, 5.9, 2.2, [
        {"text": "Origin 00:00 of day D", "size": 26, "bold": True, "color": BLUE, "space_after": 16},
        {"text": "L = 168, H = 24", "size": 22, "color": GREY_DARK, "space_after": 12},
        {"text": f"X [{N_SAMPLES},168,1] -> Y [{N_SAMPLES},24]", "size": 22, "color": GREY_DARK},
    ])
    data = [
        ["Class", "Variables", "At 00:00 of D"],
        ["Past dynamic", "Past load", "Known; also target history"],
        ["Past only", "Solar, wind", "Day D not observed"],
        ["Known future", "Weekdays,\nholidays, month", "Calendar, known"],
        ["Static", "None", "One national series"],
        ["Benchmark", "Terna forecast", "Never an input"],
    ]
    fills = [[None] * 3 for _ in data]
    for i in range(1, len(data)):
        if i % 2 == 0:
            fills[i] = [PALE_GREY] * 3
    add_table(slide, 6.88, 1.50, [1.42, 1.83, 2.65], [0.52, 0.60, 0.60, 0.76, 0.60, 0.60], data,
              font_size=14.5, header_size=14.5, fills=fills)
    set_notes(
        slide,
        "Now the formal setup. For a target day D, the forecast origin is midnight at the start of D, the "
        "end of D minus one. The input is the 168 hourly loads before the origin, and the target is the "
        "24 hourly values of day D, predicted directly, so there is no recursive error accumulation. The "
        "table classifies my variables: past load is observed before the origin, solar and wind are "
        "past-observed only, calendar variables are known in advance, and Terna's forecast is never an "
        "input.",
    )
    return slide


def slide_07_pipeline(prs, pipeline_png: Path):
    slide = add_slide(prs, "Frozen protocol: from raw hours to one test evaluation")
    add_picture(slide, pipeline_png, 0.667, 1.48, 12.0, 4.4)
    add_text(slide, 0.667, 6.22, 12.0, 0.40,
             [{"text": "Selected on 2019 validation; scored once on 2020 test.", "size": 19, "color": GREY_DARK,
               "align": PP_ALIGN.CENTER}], anchor=MSO_ANCHOR.MIDDLE)
    set_notes(
        slide,
        "This diagram is the whole protocol in one picture. Raw hourly data become daily windows of 168 "
        "inputs and 24 outputs. The split is chronological: training, validation, and a test set that stays "
        "locked away. Scaling is fitted on training targets only. The models compete on 2019 validation, "
        "where I freeze the final choice, and only then is 2020 scored, once, after refitting everything on "
        "training plus validation. Every number in this talk follows this path.",
    )
    return slide


def slide_08_split(prs, timeline_png: Path):
    slide = add_slide(prs, "Chronological split with zero shared target hours")
    add_picture(slide, timeline_png, 0.667, 1.26, 12.0, 2.5)
    add_line(slide, ML, 3.98, SW - ML, 3.98, color=RULE, width_pt=0.9)
    cols = [
        (ML + 0.05, "0", "shared target hours\nwith training inputs"),
        (4.70, f"{SCALER_MEAN:,.1f} MW", "train-only scaler mean"),
        (8.80, "2018", "inner-validation for\nearly stopping"),
    ]
    for x, big, cap in cols:
        add_text(slide, x, 4.22, 3.75, 0.72, [{"text": big, "size": 36, "bold": True, "color": BLUE}],
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(slide, x, 5.00, 3.70, 0.95,
                 [{"text": line, "size": 19, "color": GREY_DARK, "line_spacing": 1.08} for line in cap.split("\n")])
    add_line(slide, 4.52, 4.20, 4.52, 6.05, color=RULE, width_pt=0.9)
    add_line(slide, 8.62, 4.20, 8.62, 6.05, color=RULE, width_pt=0.9)
    set_notes(
        slide,
        "Three defences against leakage. First, the split is chronological by target day, and training "
        "inputs share zero hours with validation or test targets, because target days do not overlap, so no "
        "embargo is needed. Second, the scaler is fitted on training targets only: mean 33,165.9 megawatts, "
        "standard deviation 7,525.1. Third, early stopping never looks at 2019; it uses an inner validation "
        "inside training, the chronological last twenty percent, 289 days at the end of 2018.",
        demo="open notebooks/02_split_and_leakage.ipynb, scroll to section 2 'Chronological split and sample "
             "audit' assertions output and point at 'Shared hours (training input and validation/test "
             "target): 0'.",
    )
    return slide


def slide_09_baselines(prs):
    slide = add_slide(prs, "Calendar features and lags bring Ridge down to 798.4 MW")
    def row(model, feats="—", alpha="—", mae=None, rmse=None):
        return [model, feats, alpha,
                mw(mae) if mae is not None else "—",
                mw(rmse) if rmse is not None else "—"]

    v3 = val3
    data = [
        ["Model", "Features", "Alpha", "MAE (MW)", "RMSE (MW)"],
        row("Constant hourly mean", mae=V(v3, "constant_hourly_mean"), rmse=V(v3, "constant_hourly_mean", "RMSE_MW")),
        row("Persistence (day D-1)", mae=V(v3, "persistence_day_ahead"), rmse=V(v3, "persistence_day_ahead", "RMSE_MW")),
        row("Seasonal naive (day D-7)", mae=SN_VAL, rmse=SN_VAL_RMSE),
        row("Persistence + naive average", mae=V(v3, "combo_persistence_weekly"), rmse=V(v3, "combo_persistence_weekly", "RMSE_MW")),
        row("Ridge: lags only", f"{v3['ridge_lags_only']['n_features']}", f"{float(v3['ridge_lags_only']['alpha']):.4f}",
            V(v3, "ridge_lags_only"), V(v3, "ridge_lags_only", "RMSE_MW")),
        row("Ridge: lags + calendar", f"{v3['ridge_lags_calendar']['n_features']}", f"{float(v3['ridge_lags_calendar']['alpha']):.4f}",
            V(v3, "ridge_lags_calendar"), V(v3, "ridge_lags_calendar", "RMSE_MW")),
        row("Ridge: lags + calendar + daily", f"{v3['ridge_lags_calendar_daily']['n_features']}",
            f"{float(v3['ridge_lags_calendar_daily']['alpha']):.4f}", RIDGE_VAL, RIDGE_VAL_RMSE),
        row("Terna day-ahead (reference)", mae=TERNA_VAL, rmse=TERNA_VAL_RMSE),
    ]
    fills = [[None] * 5 for _ in data]
    for i in (1, 2, 3, 4, 8):
        fills[i] = [PALE_GREY] * 5
    fills[7] = [PALE_BLUE] * 5
    bolds = {(7, 0), (7, 3), (7, 4)}
    colors = {(8, 0): GREY, (8, 3): GREY, (8, 4): GREY}
    add_table(slide, ML, 1.45, [5.15, 1.45, 1.35, 1.75, 1.85], [0.50] + [0.455] * 8, data,
              font_size=15.5, header_size=15, fills=fills, bolds=bolds, colors=colors, italic_rows=(8,),
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
              last_row_line="A6A6A6")
    add_text(slide, ML, 6.08, 11.9, 0.40,
             [{"text": "Alpha chosen by expanding TimeSeriesSplit inside training only.", "size": 17, "color": GREY}])
    set_notes(
        slide,
        "On validation the baseline ladder behaves as the course predicts. The constant is hopeless at "
        "4,312.8 megawatts; persistence improves to 3,208.4; weekly seasonal naive reaches 2,105.5. Ridge "
        "with 48 lags only is 1,075.2. Adding 13 calendar features cuts it to 815.7, and daily summaries "
        "bring it to 798.4. That is the largest single gain in the table, and it tells me calendar "
        "information is essential. Terna is still better at 752.5.",
        demo="open src/features.py and scroll to build_lag_features: the 48 lags read only window positions "
             "0..23 (day D-7) and 144..167 (day D-1), all strictly before the 00:00 origin.",
    )
    return slide


def slide_10_models(prs):
    slide = add_slide(prs, "Learned models need calendar fusion; GRU leads validation")
    data = [
        ["Family", "Best variant", "Params", "Receptive field / attention", "Validation MAE (MW)"],
        ["RNN", "GRU h64 + calendar", f"{PARAMS_GRU:,}", "168 sequential steps", f"{mw(GRU_VAL)} ± {GRU_VAL_STD:.1f}"],
        ["CNN", "TCN K=2 + calendar", f"{PARAMS_TCN:,}", f"receptive field {RF_TCN} h", f"{mw(CNN_VAL)} ± {CNN_VAL_STD:.1f}"],
        ["Transformer", "7 daily patches + calendar", f"{PARAMS_TRF:,}",
         f"{SCORES_PATCH} vs {SCORES_RAW:,} scores/head", f"{mw(TRF_VAL)} ± {TRF_VAL_STD:.1f}"],
    ]
    fills = [[None] * 5 for _ in data]
    fills[1] = [PALE_BLUE] * 5
    bolds = {(1, 0), (1, 1), (1, 4)}
    add_table(slide, ML, 1.95, [1.50, 3.10, 1.15, 3.65, 2.55], [0.58, 0.78, 0.78, 0.78], data,
              font_size=16, header_size=15, fills=fills, bolds=bolds,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
              last_row_line="A6A6A6")
    add_text(slide, ML, 5.55, 11.9, 0.40,
             [{"text": f"3-seed mean ± std; load-only variants all worse than Ridge ({mw(RIDGE_VAL)} MW).",
               "size": 17, "color": GREY}])
    set_notes(
        slide,
        "For the learned models I kept every layer standard Keras. The GRU reads the 168 hours "
        "sequentially, has 16,152 parameters with calendar fusion, and has the best validation mean. The "
        "TCN uses dilations up to 128, a receptive field of 256 hours. The patch Transformer turns the week "
        "into seven daily patches: 49 attention scores per head instead of 28,224, 576 times fewer. Every "
        "configuration uses three seeds, and the load-only variants are all worse than Ridge.",
        demo="open notebooks/06_attention_models.ipynb, scroll to section 5 'Architectures, parameter counts "
             "and attention score counts' and point at the line 'raw T=168 -> 168^2 = 28224 scores per head "
             "... patch T=7 -> 7^2 = 49 ... ratio = 576x fewer scores per head'.",
    )
    return slide


def slide_11_validation(prs, val_png: Path):
    slide = add_slide(prs, "GRU leads validation at 689.6 MW, but margins sit in noise")
    add_picture(slide, val_png, 0.667, 1.42, 12.0, 5.0)
    set_notes(
        slide,
        "This is the 2019 validation comparison, 363 days, best model per family. The dashed line is Terna "
        "at 752.5 megawatts. The GRU with calendar reaches 689.6, about 63 megawatts better than Terna in "
        "mean absolute error, and the patch Transformer is second at 699.9. But I do not over-read these "
        "margins: the gap between the GRU and the Transformer is only 10.3 megawatts, inside the fifty to "
        "seventy megawatt run-to-run noise band, and Terna remains a reference with a timing caveat.",
    )
    return slide


def slide_12_test(prs, test_png: Path):
    slide = add_slide(prs, "On 2020 test Terna stays first; lockdown drives the gap")
    add_picture(slide, test_png, 0.667, 1.23, 12.0, 4.9)
    add_text(slide, 0.667, 6.31, 12.0, 0.50,
             [{"text": "GRU beats Ridge, Terna wins overall, gap comes from lockdown.", "size": 21, "bold": True,
               "color": BLUE, "align": PP_ALIGN.CENTER}], anchor=MSO_ANCHOR.MIDDLE)
    set_notes(
        slide,
        "Then I refitted on training plus validation and scored the 2020 test once. The honest summary is "
        "on the slide: the GRU beats Ridge overall, 802.6 against 909.8 megawatts, but Terna wins overall at "
        "719.8, and all three seeds lose to it. The lockdown bars show where the gap comes from. Outside "
        "lockdown the GRU is 689.5 and Ridge 680.9, essentially tied. Inside lockdown the GRU rises to "
        "1,250.8 with a seed standard deviation of 308.2, and Ridge to 1,817.0.",
        demo="open notebooks/07_final_test.ipynb, scroll to section 6 'One-time scoring output, saved "
             "results and figures' and point at 'TEST EVALUATED ONCE ON 2026-12-19 05:50:56' and the "
             "overall / lockdown / non-lockdown table.",
    )
    return slide


def slide_13_lockdown(prs):
    slide = add_slide(prs, "Lockdown is a regime shift: errors jump, Terna does not")
    add_picture(slide, ROOT / "figures" / "19_test_lockdown_week.png", 0.50, 1.32, 8.48, 8.48 * 0.625)
    tbl_x = 9.07
    data = [
        ["Model", "Non-lockdown\n218 days", "Lockdown\n55 days"],
        ["Ridge", mw(T(RD_T, "non_lockdown")), mw(T(RD_T, "lockdown"))],
        ["GRU", mw(T(GRU_T, "non_lockdown")), mw(T(GRU_T, "lockdown"))],
        ["Terna", mw(T(TE_T, "non_lockdown")), mw(T(TE_T, "lockdown"))],
    ]
    fills = [[None] * 3 for _ in data]
    fills[3] = [PALE_BLUE] * 3
    bolds = {(3, 0), (3, 2)}
    add_table(slide, tbl_x, 1.48, [0.84, 1.60, 1.26], [0.64, 0.45, 0.45, 0.45], data,
              font_size=15.5, header_size=14, fills=fills, bolds=bolds,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER], last_row_line="A6A6A6")
    add_rect(slide, tbl_x, 3.95, 0.05, 1.62, BLUE)
    add_text(slide, tbl_x + 0.20, 3.88, 3.50, 1.9, [
        {"text": "Timing caveat:", "size": 18, "bold": True, "color": BLUE, "space_after": 5},
        {"text": "Our 00:00 origin sees more of D-1", "size": 16, "color": GREY_DARK, "line_spacing": 1.12},
        {"text": "than Terna's earlier forecast.", "size": 16, "color": GREY_DARK, "line_spacing": 1.12},
    ])
    set_notes(
        slide,
        "This figure explains the regime shift. On top, the lockdown week of sixth to twelfth April: actual "
        "load drops far below what Ridge and the GRU expect, because training from 2015 to 2019 never "
        "contained such a shock. The red GRU line is the secondary seed-average ensemble. Ridge's weekly "
        "error is 2,497.6 megawatts; Terna's is 522.1. In the normal July week all three are close. So this "
        "is a distribution shift, not a tuning problem, and the timing caveat still holds.",
        demo="open DECISIONS.md row 17: our origin is 00:00 of day D while Terna's day-ahead forecast is "
             "prepared earlier on day D-1, so the comparison is a reference, not a fair contest.",
    )
    return slide


def slide_14_next(prs):
    slide = add_slide(prs, "Next steps: weather, monitoring, DST, fair timing")
    items = [
        ("Weather forecasts", " as known-future inputs"),
        ("Monitoring and retraining", ""),
        ("DST alignment", " of window blocks"),
        ("Fair-timing benchmark", " at Terna's origin"),
    ]
    top = 1.82
    step = 1.12
    for k, (lead, rest) in enumerate(items):
        y = top + k * step
        add_rect(slide, ML + 0.02, y + 0.22, 0.075, 0.30, BLUE)
        add_text(slide, ML + 0.32, y + 0.08, 11.6, 0.58,
                 [{"runs": [(lead, {"size": 25, "bold": True, "color": BLUE}),
                            (rest, {"size": 25, "color": GREY_DARK})]}], anchor=MSO_ANCHOR.MIDDLE)
        if k < len(items) - 1:
            add_line(slide, ML + 0.02, y + 0.90, SW - ML, y + 0.90, color=RULE, width_pt=0.75)
    set_notes(
        slide,
        "So what would I do next? First, add weather forecasts, or day-ahead solar and wind forecasts, "
        "issued before the origin as known-future inputs, because actual weather on day D is unknown at "
        "midnight and solar and wind are incomplete in the data. Second, in deployment I would monitor "
        "rolling errors and retrain or roll the training window after a regime shift. Third, fix the "
        "one-hour misalignment of the window blocks around daylight-saving changes. And fourth, move my "
        "forecast origin to Terna's publication time for a fair-timing benchmark.",
    )
    return slide


def slide_15_summary(prs):
    slide = add_slide(prs, "Summary: GRU beats Ridge; Terna wins; lockdown explains why")
    data = [
        ["MAE (MW)", "Validation 2019", "Test 2020", "Test, no lockdown"],
        ["Seasonal naive", mw(SN_VAL), mw(T(SN_T, "overall")), mw(T(SN_T, "non_lockdown"))],
        ["Ridge", mw(RIDGE_VAL), mw(T(RD_T, "overall")), mw(T(RD_T, "non_lockdown"))],
        ["GRU mean", mw(GRU_VAL), mw(T(GRU_T, "overall")), mw(T(GRU_T, "non_lockdown"))],
        ["Terna", mw(TERNA_VAL), mw(T(TE_T, "overall")), mw(T(TE_T, "non_lockdown"))],
    ]
    fills = [[None] * 4 for _ in data]
    fills[3] = [PALE_BLUE] * 4
    bolds = {(3, 0), (3, 1), (3, 2), (3, 3)}
    add_table(slide, ML, 2.45, [1.90, 1.80, 1.75, 2.05], [0.52, 0.56, 0.56, 0.56, 0.56], data,
              font_size=16, header_size=14.5, fills=fills, bolds=bolds,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER], last_row_line="A6A6A6")
    add_text(slide, ML, 5.50, 7.5, 0.36,
             [{"text": "MAE (MW); GRU = mean of three seeds.", "size": 15.5, "color": GREY}])
    add_line(slide, 8.68, 2.50, 8.68, 5.60, color=RULE, width_pt=0.9)
    add_text(slide, 9.05, 3.10, 3.70, 0.90,
             [{"text": "Thank you", "size": 46, "bold": True, "color": BLUE}], anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 9.05, 4.10, 3.70, 0.50,
             [{"text": "Questions?", "size": 26, "color": GREY_DARK}], anchor=MSO_ANCHOR.MIDDLE)
    set_notes(
        slide,
        "To close: the learned models only work here with calendar information. The GRU beats "
        "Ridge, on validation and on test, but it does not beat Terna overall. Outside lockdown the GRU and "
        "Ridge are essentially tied, so the overall win over Ridge comes from the lockdown months, where "
        "both fitted models broke. I did not tune anything after seeing the test. With more time I would add "
        "weather inputs, monitor and retrain for regime shifts, and align my origin with Terna's. Thank "
        "you. I am happy to take questions.",
    )
    return slide


def ensure_notes_master_id(prs) -> None:
    """Register the notes master in presentation.xml (p:notesMasterIdLst).

    python-pptx creates a notes master part plus notes slides when notes are
    added, but leaves out the notesMasterIdLst entry. PowerPoint tolerates the
    omission; macOS QuickLook hangs on it, so we write the complete package.
    """
    rid = None
    for rel in prs.part.rels.values():
        if rel.reltype.endswith("/notesMaster"):
            rid = rel.rId
    if rid is None:
        return
    pres = prs.part._element
    for el in pres.findall(qn("p:notesMasterIdLst")):
        pres.remove(el)
    lst = etree.Element(qn("p:notesMasterIdLst"))
    mid = etree.SubElement(lst, qn("p:notesMasterId"))
    mid.set(qn("r:id"), rid)
    idx = 0
    for i, child in enumerate(list(pres)):
        if child.tag == qn("p:sldMasterIdLst"):
            idx = i + 1
    pres.insert(idx, lst)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
_PIL_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def _pil(size_pt: float, bold: bool):
    key = (size_pt, bold)
    if key not in _PIL_CACHE:
        idx = 1 if bold else 0
        _PIL_CACHE[key] = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(round(size_pt * 4)), index=idx)
    return _PIL_CACHE[key]


def text_width_in(text: str, size_pt: float, bold: bool = False) -> float:
    # 4% safety margin on bold runs: QuickLook/PowerPoint bold faces run wider than PIL's metrics
    w = _pil(size_pt, bold).getlength(text) / (4 * 72)
    return w * (1.04 if bold else 1.0)


def iter_paragraphs(tf):
    for p in tf.paragraphs:
        runs = [(r.text, (r.font.size.pt if r.font.size else 18), bool(r.font.bold)) for r in p.runs]
        if runs:
            yield runs


def verify(pptx_path: Path) -> bool:
    prs = Presentation(str(pptx_path))
    sw, sh = prs.slide_width / Inches(1), prs.slide_height / Inches(1)
    print(f"\n=== VERIFY {pptx_path.name} === presentation slide size: {sw:.3f} x {sh:.3f} in")
    print(f"Slide count: {len(prs.slides)}")
    bounds_issues, fit_issues, note_issues = [], [], []
    titles = []
    for n, slide in enumerate(prs.slides, start=1):
        title = ""
        words_text, words_table = 0, 0
        for shape in slide.shapes:
            # bounds
            l, t = shape.left / Inches(1), shape.top / Inches(1)
            r, b = l + shape.width / Inches(1), t + shape.height / Inches(1)
            if l < -1e-4 or t < -1e-4 or r > sw + 1e-4 or b > sh + 1e-4:
                bounds_issues.append(f"slide {n}: shape '{shape.name}' L{l:.3f} T{t:.3f} R{r:.3f} B{b:.3f}")
            if shape.name == "Title" and shape.has_text_frame:
                title = shape.text_frame.text
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt and shape.name != "SlideNumber":
                    words_text += len(txt.split())
                for runs in iter_paragraphs(shape.text_frame):
                    total = sum(text_width_in(t_, s_, b_) for t_, s_, b_ in runs)
                    avail = shape.width / Inches(1)
                    if total > avail + 0.03:
                        label = "".join(t_ for t_, _, _ in runs)
                        fit_issues.append(f"slide {n}: textbox '{shape.name}' '{label[:48]}' needs {total:.2f} in > {avail:.2f} in")
            if shape.has_table:
                tbl = shape.table
                for i, row in enumerate(tbl.rows):
                    for j, cell in enumerate(row.cells):
                        col_w = tbl.columns[j].width / Inches(1) - 0.18
                        for runs in iter_paragraphs(cell.text_frame):
                            txt = "".join(t_ for t_, _, _ in runs)
                            words_table += len(txt.split())
                            total = sum(text_width_in(t_, s_, b_) for t_, s_, b_ in runs)
                            if total > col_w + 0.02:
                                fit_issues.append(f"slide {n}: table cell ({i},{j}) '{txt[:44]}' needs {total:.2f} in > {col_w:.2f} in")
        notes_tf = slide.notes_slide.notes_text_frame if slide.has_notes_slide else None
        notes_text = notes_tf.text if notes_tf is not None else ""
        speech = notes_text.split("LIVE DEMO:")[0].strip()
        has_demo = "LIVE DEMO:" in notes_text
        n_speech = len(speech.split())
        if not (60 <= n_speech <= 90):
            note_issues.append(f"slide {n}: speech words {n_speech} outside 60-90")
        titles.append(title)
        print(f"{n:2d} | title: {title}")
        print(f"   | visible words: text {words_text}, table {words_table} (total {words_text + words_table})"
              f" | notes: {n_speech} words | LIVE DEMO: {'yes' if has_demo else 'no'}")
    print(f"\nTitles found: {sum(1 for t in titles if t)}/{len(prs.slides)}")
    print(f"Bounds issues: {len(bounds_issues)}")
    for s in bounds_issues:
        print("  BOUNDS:", s)
    print(f"Text-fit warnings: {len(fit_issues)}")
    for s in fit_issues:
        print("  FIT:", s)
    print(f"Notes issues: {len(note_issues)}")
    for s in note_issues:
        print("  NOTES:", s)
    ok = not bounds_issues and not fit_issues and not note_issues
    print("RESULT:", "PASS" if ok else "CHECK WARNINGS ABOVE")
    return ok


# ---------------------------------------------------------------------------
def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    _mpl_style()
    val_png = make_validation_chart()
    test_png = make_test_chart()
    timeline_png = make_timeline_chart()
    pipeline_png = make_pipeline_chart()
    print("Generated figures:")
    for p in (val_png, test_png, timeline_png, pipeline_png):
        print(f"  {p.relative_to(ROOT)}  ({p.stat().st_size / 1024:.0f} kB)")

    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    PAGE["n"] = 0
    NOTES.clear()
    slide_01_title(prs)
    slide_02_why(prs)
    slide_03_data(prs)
    slide_04_calendar(prs)
    slide_05_acf(prs)
    slide_06_formulation(prs)
    slide_07_pipeline(prs, pipeline_png)
    slide_08_split(prs, timeline_png)
    slide_09_baselines(prs)
    slide_10_models(prs)
    slide_11_validation(prs, val_png)
    slide_12_test(prs, test_png)
    slide_13_lockdown(prs)
    slide_14_next(prs)
    slide_15_summary(prs)
    ensure_notes_master_id(prs)
    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX.relative_to(ROOT)} ({OUT_PPTX.stat().st_size / 1024:.0f} kB)")
    ok = verify(OUT_PPTX)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
