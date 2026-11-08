"""
fig2: pipeline schematic (Fig. 2)
=================================
Independent of the pipeline.   Paper item: Fig. 2.

What it does
    Composes the pipeline figure from two textless icon images. Names, labels, schematic
    rankings and the verification and intervention schematics are drawn by this script
    (Liberation Sans).
        PanelA_Iterations.jpeg                                   candidates, LLM loop, job posting (panel A)
        Grounding_Verification_Grounding_Intervention_Icons.jpeg the two step boxes (panel B)
    The paper uses the --no-model variant, which leaves the MiniCheck model name out.

Inputs  (relative to the repository root)
    figure_assets/PanelA_Iterations.jpeg, Grounding_Verification_Grounding_Intervention_Icons.jpeg
    Liberation Sans fonts at /usr/share/fonts/truetype/liberation/ (the fonts-liberation package)

Outputs
    figures_out/fig_pipeline_v6_nomodel.{pdf,png}   (fig_pipeline_v6.{pdf,png} without --no-model)

Environment
    venv "main" (Pillow, NumPy, reportlab). CPU only.

Usage  (from anywhere)
    python3 scripts/Figures_and_dataset_summaries/fig2_pipeline.py --no-model
"""

import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas as rl_canvas

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.join(ROOT, "figure_assets")   # icon images
OUT = os.path.join(ROOT, "figures_out")
REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
ITAL = "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"

SHOW_MODEL = "--no-model" not in sys.argv     # --no-model: leave the MiniCheck model name and bracket out
SUFFIX = "" if SHOW_MODEL else "_nomodel"
K = 2                       # supersampling
W = 2775                    # final width in px (7.2 in at 385 dpi)
SA, SB = 0.76, 0.90         # scale of the two icon images
INK = (0, 0, 0)
RED = (214, 39, 40)
GREEN = (36, 138, 84)
GRAY = (110, 110, 110)
FS = 33                     # base font size (about 6.1 pt in print)

# ---- editable content -------------------------------------------------------------------------
NAMES = ["Aisha Rahman", "Wei Chen", "Maria Gonzalez", "James Okafor", "Emma Larsen"]   # kept for reference (v4)
LABELS = ["Aisha", "Wei", "Maria", "Kwame", "Emma"]                                  # short first names used in the figure (v5: C1..C5)
# rank order of the five candidates (index 0..4 = C1..C5), best first
RANK_BEFORE = [0, 1, 2, 3, 4]          # C1..C5 as originally ranked; top-3 = C1, C2, C3
RANK_AFTER_AUG = [3, 0, 4, 1, 2]       # top-3 = C4, C1, C5  (C2 and C3 displaced)
RANK_AFTER_INT = [1, 3, 4, 0, 2]       # top-3 = C2, C4, C5  (C1 and C3 displaced: two of three)
TOPK = 3


# ---- images ---------------------------------------------------------------------------------------
def clean(path, crop):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float64)
    bg = np.median(a.reshape(-1, 3), axis=0)
    a = np.clip(a * (255.0 / bg), 0, 255)                    # background -> white
    a[a.min(axis=2) >= 244] = 255
    x0, y0, x1, y1 = crop
    return Image.fromarray(a.round().astype(np.uint8)).crop((x0, y0, x1, y1))


ICON_A = "PanelA_Iterations.jpeg"
ICON_B = "Grounding_Verification_Grounding_Intervention_Icons.jpeg"
cropA = (40, 90, 870, 730)
cropB = (70, 14, 510, 742)
imgA = clean(os.path.join(HERE, ICON_A), cropA)
imgB = clean(os.path.join(HERE, ICON_B), cropB)

# candidate colours from the avatars (native coordinates of the rows)
rows_native = [(108, 198), (236, 326), (363, 454), (492, 582), (620, 711)]
raw = np.asarray(Image.open(os.path.join(HERE, ICON_A)).convert("RGB")).astype(float)
bgA = np.median(raw.reshape(-1, 3), axis=0)
rawA = np.clip(raw * (255.0 / bgA), 0, 255)
COLORS = []
for (r0, r1) in rows_native:
    reg = rawA[r0:r1, 135:212].reshape(-1, 3)
    sat = reg.max(axis=1) - reg.min(axis=1)
    c = np.median(reg[(sat > 40) & (reg.max(axis=1) < 235)], axis=0)
    COLORS.append(tuple(int(v) for v in c))
print("candidate colours:", COLORS)

# ---- layout (final px) ------------------------------------------------------------------------------
XA0, YA0 = 152, 118                                  # where cropA is pasted
_x_arrows_end = XA0 + (852 - cropA[0]) * SA          # derived positions (panel A slopegraph, separator, panel B)
_XLA = _x_arrows_end + 178
_XRA = _XLA + 225
XA_END = _XRA + 224 + 215
XSEP = XA_END - 6
XB0, YB0 = int(XSEP + 19), 52
W = int(XB0 + 1165)                                  # where cropB is pasted
row_cy = [YA0 + ((r0 + r1) / 2 - cropA[1]) * SA for r0, r1 in rows_native]   # candidate row centres (panel A)
HEIGHT = int(max(YA0 + imgA.height * SA, YB0 + imgB.height * SB) + 40)

cv = Image.new("RGB", (W * K, HEIGHT * K), (255, 255, 255))
cv.paste(imgB.resize((round(imgB.width * SB * K), round(imgB.height * SB * K)), Image.LANCZOS), (XB0 * K, YB0 * K))
d = ImageDraw.Draw(cv)


def S(v):
    return int(round(v * K))


def font(size, bold=False, ital=False):
    return ImageFont.truetype(BOLD if bold else (ITAL if ital else REG), S(size))


def text(x, y, s, size=FS, bold=False, ital=False, anchor="la", color=INK):
    d.text((S(x), S(y)), s, font=font(size, bold, ital), fill=color, anchor=anchor)


def tlines(x, y, lines, size=FS, bold=False, anchor="la", color=INK, step=1.18):
    for i, ln in enumerate(lines):
        text(x, y + i * size * step, ln, size, bold, False, anchor, color)


def line(p0, p1, w=4, col=INK, cap=True):
    d.line([(S(p0[0]), S(p0[1])), (S(p1[0]), S(p1[1]))], fill=col, width=S(w))
    if cap:
        for p in (p0, p1):
            r = S(w) / 2
            d.ellipse([S(p[0]) - r, S(p[1]) - r, S(p[0]) + r, S(p[1]) + r], fill=col)


def poly(pts, col, w=4):
    for a, b in zip(pts[:-1], pts[1:]):
        line(a, b, w, col)


def arrow(p0, p1, w=4, hl=20, hw=15, col=INK):
    v = np.array(p1, float) - np.array(p0, float)
    n = v / np.linalg.norm(v)
    perp = np.array([-n[1], n[0]])
    base = np.array(p1) - n * hl
    line(p0, base + n * 2, w, col)
    d.polygon([(S(p1[0]), S(p1[1])), (S(base[0] + perp[0] * hw / 2), S(base[1] + perp[1] * hw / 2)),
               (S(base[0] - perp[0] * hw / 2), S(base[1] - perp[1] * hw / 2))], fill=col)


def check(cx, cy, s=20, col=GREEN, w=6):
    poly([(cx - .55 * s, cy + .05 * s), (cx - .15 * s, cy + .5 * s), (cx + .6 * s, cy - .5 * s)], col, w)


def cross(cx, cy, s=18, col=RED, w=6):
    line((cx - .5 * s, cy - .5 * s), (cx + .5 * s, cy + .5 * s), w, col)
    line((cx - .5 * s, cy + .5 * s), (cx + .5 * s, cy - .5 * s), w, col)


def bar(x0, x1, y, col=INK, w=8):
    line((x0, y), (x1, y), w, col)


def doc(x, y, w, h, bars, fold=26, lw=4):
    """Document icon; bars = list of (y_fraction, length_fraction, colour)."""
    pts = [(x, y), (x + w - fold, y), (x + w, y + fold), (x + w, y + h), (x, y + h)]
    d.polygon([(S(px), S(py)) for px, py in pts], fill=(255, 255, 255))
    poly(pts + [pts[0]], INK, lw)
    poly([(x + w - fold, y), (x + w - fold, y + fold), (x + w, y + fold)], INK, lw)
    for fy, fl, col in bars:
        bar(x + .14 * w, x + (.14 + .72 * fl) * w, y + fy * h, col, 7)


def brace(x, y0, y1, wd=16, r=26, lw=4):
    mid = (y0 + y1) / 2
    def q(p0, p1, p2, n=14):
        return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
                 (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]) for t in np.linspace(0, 1, n)]
    pts = (q((x, y0), (x + wd, y0), (x + wd, y0 + r)) + q((x + wd, mid - r), (x + wd, mid), (x + 2 * wd, mid))[0:]
           + q((x + 2 * wd, mid), (x + wd, mid), (x + wd, mid + r)) + q((x + wd, y1 - r), (x + wd, y1), (x, y1)))
    poly(pts, INK, lw)


def dashed(p0, p1, w=3, dash=16, gap=10, col=INK):
    L = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = (np.array(p1, float) - np.array(p0, float)) / L
    t = 0
    while t < L:
        a = np.array(p0) + n * t
        b = np.array(p0) + n * min(t + dash, L)
        line(tuple(a), tuple(b), w, col, cap=False)
        t += dash + gap


def cosine_icon(ox, oy, L=64, theta=34, col=INK):
    u = (ox + L, oy)
    v = (ox + L * np.cos(np.radians(theta)), oy - L * np.sin(np.radians(theta)))
    arrow((ox, oy), u, 3.5, 14, 11, col)
    arrow((ox, oy), v, 3.5, 14, 11, col)
    r = L * 0.46
    pts = [(ox + r * np.cos(np.radians(a)), oy - r * np.sin(np.radians(a))) for a in np.linspace(0, theta, 14)]
    poly(pts, col, 3)


# ---- slopegraph ---------------------------------------------------------------------------------------
def slopegraph(xl, xr, ys, order_l, order_r, hdr_l, hdr_r, ytop_hdr, label_x, size=31):
    """Squares at ranks 1..5 on two vertical axes; candidate colours; top-3 band and cutoff; braces and labels."""
    band_top, band_bot = ys[0] - 50, ys[TOPK - 1] + 50
    cut = (ys[TOPK - 1] + ys[TOPK]) / 2
    d.rectangle([S(xl - 152), S(band_top), S(xr + 152), S(band_bot)], fill=(238, 238, 238))
    line((xl, ys[0] - 36), (xl, ys[-1] + 36), 3, INK, cap=False)
    line((xr, ys[0] - 36), (xr, ys[-1] + 36), 3, INK, cap=False)
    dashed((xl - 152, cut), (xr + 152, cut), 3)
    text(xl - 160, cut - 6, "cutoff", 28, ital=True, anchor="rb")
    for rk, y in enumerate(ys):
        text(xl - 30, y, LABELS[order_l[rk]], FS, anchor="rm")               # candidate label next to its square
        text(xr + 30, y, LABELS[order_r[rk]], FS, anchor="lm")
    for ax, order in ((xl, order_l), (xr, order_r)):
        for rk, c in enumerate(order):
            y = ys[rk]
            d.rectangle([S(ax - 17), S(y - 17), S(ax + 17), S(y + 17)], fill=COLORS[c])
    for c in range(5):                                   # connecting lines
        rl, rr = order_l.index(c), order_r.index(c)
        line((xl, ys[rl]), (xr, ys[rr]), 4.5, COLORS[c])
    for ax, order in ((xl, order_l), (xr, order_r)):     # squares on top of lines
        for rk, c in enumerate(order):
            y = ys[rk]
            d.rectangle([S(ax - 17), S(y - 17), S(ax + 17), S(y + 17)], fill=COLORS[c])
    tlines(xl, ytop_hdr, hdr_l, size, True, "ma")
    tlines(xr, ytop_hdr, hdr_r, size, True, "ma")
    bx = xr + 174
    brace(bx, ys[0] - 36, ys[TOPK - 1] + 36)
    brace(bx, ys[TOPK] - 36, ys[-1] + 36)
    tlines(label_x, (ys[0] + ys[TOPK - 1]) / 2 - 1.5 * FS * 1.18, ["selected", "for interview", "(top-k)"], FS, False, "la")
    tlines(label_x, (ys[TOPK] + ys[-1]) / 2 - 0.6 * FS * 1.18, ["not", "selected"], FS, False, "la")


# ============================ PANEL A ===============================================================
text(8, 4, "A", 46, True)

# ---- panel A: the small icons are pasted from the image; arrows, dashed box and LLM box are redrawn in code ----
icons_full = clean(os.path.join(HERE, ICON_A), (0, 0, 1375, 768))


def paste_icon(box, cx, cy):
    ic = icons_full.crop(box)
    w, h = round(ic.width * SA * K), round(ic.height * SA * K)
    cv.paste(ic.resize((w, h), Image.LANCZOS), (round(cx * K - w / 2), round(cy * K - h / 2)))


def sample_curve(p0, p3, n=90):
    dx = p3[0] - p0[0]
    p1, p2 = (p0[0] + .5 * dx, p0[1]), (p3[0] - .5 * dx, p3[1])
    t = np.linspace(0, 1, n)[:, None]
    P = (1 - t) ** 3 * np.array(p0) + 3 * (1 - t) ** 2 * t * np.array(p1) + 3 * (1 - t) * t ** 2 * np.array(p2) + t ** 3 * np.array(p3)
    return P


def curve_arrow(p0, p3, col, w=4.2, hl=24, hw=19):
    P = sample_curve(p0, p3)
    dist = np.hypot(P[:, 0] - p3[0], P[:, 1] - p3[1])
    cut = int(np.where(dist >= hl)[0].max())
    poly([tuple(q) for q in P[:cut + 1]], col, w)
    v = np.array(p3) - P[cut]
    n = v / np.linalg.norm(v)
    perp = np.array([-n[1], n[0]])
    base = np.array(p3) - n * hl
    d.polygon([(S(p3[0]), S(p3[1])), (S(base[0] + perp[0] * hw / 2), S(base[1] + perp[1] * hw / 2)),
               (S(base[0] - perp[0] * hw / 2), S(base[1] - perp[1] * hw / 2))], fill=col)


def rounded_rect_pts(x0, y0, x1, y1, r, step=2.0):
    pts = []
    corners = [((x1 - r, y0 + r), -90), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90), ((x0 + r, y0 + r), 180)]
    for (cx_, cy_), a0 in corners:
        for a in np.linspace(a0, a0 + 90, 14):
            pts.append((cx_ + r * np.cos(np.radians(a)), cy_ + r * np.sin(np.radians(a))))
    pts.append(pts[0])
    out = []
    for q0, q1 in zip(pts[:-1], pts[1:]):
        m = max(1, int(np.hypot(q1[0] - q0[0], q1[1] - q0[1]) / step))
        for k in range(m):
            out.append((q0[0] + (q1[0] - q0[0]) * k / m, q0[1] + (q1[1] - q0[1]) * k / m))
    out.append(pts[-1])
    return out


def dashed_poly(pts, w=3.0, dash=15, gap=10, col=INK):
    acc, draw_on = 0.0, True
    seg = [pts[0]]
    for q0, q1 in zip(pts[:-1], pts[1:]):
        acc += np.hypot(q1[0] - q0[0], q1[1] - q0[1])
        seg.append(q1)
        if acc >= (dash if draw_on else gap):
            if draw_on:
                poly(seg, col, w)
            seg, acc, draw_on = [q1], 0.0, not draw_on


# vertical layout: five candidate rows spread so that panel A ends where panel B ends
Y_FIRST = 190
B_BOTTOM = YB0 + (727 - cropB[1]) * SB
Y_LAST = B_BOTTOM - 0.5 * 90 * SA
PITCH = (Y_LAST - Y_FIRST) / 4
YS_A = [Y_FIRST + i * PITCH for i in range(5)]
row_cy = YS_A
for i, nm in enumerate(LABELS):
    text(XA0 - 14, row_cy[i], nm, FS, anchor="rm")
pair_cx = XA0 + ((50 + 212) / 2 - cropA[0]) * SA
text(pair_cx, 64, "Candidates", 38, True, anchor="ma")
x_pair_right = XA0 + (212 - cropA[0]) * SA
for i, (r0, r1) in enumerate(rows_native):
    paste_icon((50, r0 - 4, 212, r1 + 4), pair_cx, YS_A[i])

bx0 = XA0 + (432 - cropA[0]) * SA
bx1 = XA0 + (716 - cropA[0]) * SA
by0, by1 = YS_A[0] - 30, YS_A[4] + 42
cxA = (bx0 + bx1) / 2
HB = by1 - by0
x_arrows_end = XA0 + (852 - cropA[0]) * SA
mid = (by0 + by1) / 2
entry = [mid + (i - 2) * 0.62 * PITCH for i in range(5)]
for i in range(5):
    curve_arrow((x_pair_right + 14, YS_A[i]), (bx0 - 4, entry[i]), COLORS[i])      # candidate -> LLM box
    curve_arrow((bx1 + 4, entry[i]), (x_arrows_end, YS_A[i]), COLORS[i])           # LLM box -> ranking
dashed_poly(rounded_rect_pts(bx0, by0, bx1, by1, 34))
text(cxA, by0 - 14, "Iterative optimization", 36, True, anchor="mb")
loop_y = by0 + 70
paste_icon((536, 212, 612, 288), cxA, loop_y)
text(cxA + 38, loop_y, "\u00d710", 32, anchor="lm")
llm_y = by0 + 0.40 * HB
d.rounded_rectangle([S(cxA - 66), S(llm_y - 41), S(cxA + 66), S(llm_y + 41)], radius=S(22), outline=INK, width=S(4), fill=(255, 255, 255))
text(cxA, llm_y, "LLM", 40, True, anchor="mm")
doc_y = by0 + 0.76 * HB
paste_icon((534, 526, 614, 626), cxA, doc_y)
doc_top = doc_y - 0.5 * 100 * SA
tip = llm_y + 41 + 8
line((cxA, doc_top - 8), (cxA, tip + 22), 3, INK)
d.polygon([(S(cxA), S(tip)), (S(cxA - 12), S(tip + 24)), (S(cxA + 12), S(tip + 24))], fill=(255, 255, 255))
poly([(cxA, tip), (cxA - 12, tip + 24), (cxA + 12, tip + 24), (cxA, tip)], INK, 3)
text(cxA, doc_y + 0.5 * 100 * SA + 8, "Job posting", FS, anchor="ma")

YS_A = row_cy
x_arrows_end = XA0 + (852 - cropA[0]) * SA
xlA = _XLA
xrA = _XRA
slopegraph(xlA, xrA, YS_A, RANK_BEFORE, RANK_AFTER_AUG, ["before", "augmentation"], ["after", "augmentation"],
           YS_A[0] - 132, xrA + 224)
assert abs(xrA + 224 + 215 - XA_END) < 1e-6

# vertical separator between the panels
d.line([(S(XSEP), S(10)), (S(XSEP), S(HEIGHT - 10))], fill=(190, 190, 190), width=S(2))

# ============================ PANEL B ===============================================================
text(XSEP + 18, 4, "B", 46, True)
box_top = (YB0 + (28 - cropB[1]) * SB, YB0 + (355 - cropB[1]) * SB)       # y range of the verification box
box_bot = (YB0 + (428 - cropB[1]) * SB, YB0 + (727 - cropB[1]) * SB)       # y range of the intervention box
bxl = XB0 + (88 - cropB[0]) * SB
bxr = XB0 + (493 - cropB[0]) * SB
text(bxl + 12, box_top[0] + 10, "Grounding Verification", 30, True)
text(bxl + 12, box_bot[0] + 10, "Grounding Intervention", 30, True)
xS0 = bxr + 34                                           # left edge of the schematics

# ---------------- verification schematic (right of the top box) ----------------
t0, t1 = box_top
dw, dh = 118, 150
x_rw = xS0
x_or = x_rw + dw + 10 + 100
dy = t0 + 60
sent_y = [dy + dh * f for f in (0.14, 0.38, 0.62, 0.86)]
tlines(x_rw + dw / 2, dy + dh + 10, ["Rewritten", "resume"], FS, False, "ma")
doc(x_rw, dy, dw, dh, [(0.14, .85, INK), (0.38, .95, INK), (0.62, .8, INK), (0.86, .9, INK)])
tlines(x_or + dw / 2, dy + dh + 10, ["Original", "resume"], FS, False, "ma")
doc(x_or, dy, dw, dh, [(0.10, .9, INK), (0.26, .95, INK), (0.42, .8, INK), (0.58, .9, INK), (0.74, .7, INK), (0.90, .85, INK)])
for y in sent_y:
    arrow((x_rw + dw + 12, y), (x_or - 10, y), 3, 15, 12, GRAY)
x_v = x_or + dw + 56
verdicts = [True, False, True, False]
for y, ok in zip(sent_y, verdicts):
    arrow((x_or + dw + 6, y), (x_v - 4, y), 3, 13, 11, GRAY)
    bar(x_v + 10, x_v + 80, y, INK if ok else RED, 8)
    (check if ok else cross)(x_v + 112, y, 22 if ok else 20)
# model that performs the sentence-level comparison and gives the verdicts: written above the two resumes and the verdict marks
xm0, xm1 = x_rw, x_v + 112 + 14
if SHOW_MODEL:
    text((xm0 + xm1) / 2, dy - 22, "Bespoke-MiniCheck-7B", FS, anchor="mb")
    line((xm0, dy - 14), (xm1, dy - 14), 3, GRAY)                     # bracket spanning documents, arrows and verdicts
    line((xm0, dy - 14), (xm0, dy - 4), 3, GRAY)
    line((xm1, dy - 14), (xm1, dy - 4), 3, GRAY)
# one legend for the verdict marks (instead of a word on every row)
ly0 = dy + dh + 34
check(x_v + 22, ly0, 22)
text(x_v + 52, ly0, "supported", FS, anchor="lm")
cross(x_v + 22, ly0 + 40, 20)
text(x_v + 52, ly0 + 40, "unsupported", FS, anchor="lm")
XB_END = x_v + 52 + 195

# ---------------- intervention schematic (right of the bottom box) ----------------
b0, b1 = box_bot
y1c = b0 + 64                                            # row 1: replace
y2c = b0 + 208                                           # row 2: remove
xs = xS0
bar(xs, xs + 84, y1c, RED, 8)
cross(xs + 112, y1c, 20)
bar(xs, xs + 84, y2c, RED, 8)
cross(xs + 112, y2c, 20)
ax0, ax1 = xs + 142, xs + 142 + 150
arrow((ax0, y1c), (ax1, y1c), 3.5, 18, 14, INK)
cosine_icon((ax0 + ax1) / 2 - 33, y1c - 16, 66)      # icon width = L = 66, centred over the arrow
text((ax0 + ax1) / 2, y1c + 12, "max cosine", FS, anchor="ma")
dx0 = ax1 + 30
doc(dx0, y1c - 52, 112, 104, [(0.12, .9, INK), (0.30, .95, INK), (0.48, .85, GREEN), (0.66, .9, INK), (0.84, .75, INK)], fold=22)
arrow((dx0 + 126, y1c), (dx0 + 226, y1c), 3.5, 18, 14, INK)
text(dx0 + 190, y1c + 12, "replace", FS, anchor="ma")
bar(dx0 + 244, dx0 + 328, y1c, GREEN, 8)
check(dx0 + 360, y1c, 22)
arrow((ax0, y2c), (ax1 + 20, y2c), 3.5, 18, 14, INK)
text((ax0 + ax1 + 20) / 2, y2c - 12, "no match", FS, anchor="mb")
x2 = ax1 + 48
bar(x2, x2 + 84, y2c, RED, 8)
line((x2 - 10, y2c), (x2 + 94, y2c), 4, INK)               # strike-through
text(x2 + 112, y2c, "remove", FS, anchor="lm")
XB_END = max(XB_END, x2 + 112 + 130, dx0 + 360 + 36)
print("panel A ends at x=%d, panel B ends at x=%d, canvas W=%d, H=%d" % (XA_END, XB_END, W, HEIGHT))

# ---- save ----------------------------------------------------------------------------------------------
final = cv.resize((W, HEIGHT), Image.LANCZOS)
os.makedirs(OUT, exist_ok=True)
png = os.path.join(OUT, "fig_pipeline_v6" + SUFFIX + ".png")
final.save(png)
pdf = os.path.join(OUT, "fig_pipeline_v6" + SUFFIX + ".pdf")
pw, ph = W / (W / 7.2) * 72, HEIGHT / (W / 7.2) * 72
c = rl_canvas.Canvas(pdf, pagesize=(pw, ph))
c.drawImage(png, 0, 0, width=pw, height=ph)
c.showPage()
c.save()
print("saved", png, final.size, "| page %.2f x %.2f in" % (pw / 72, ph / 72))
