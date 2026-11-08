"""
fig1: resume-example figure (Fig. 1)
====================================
Independent of the pipeline.   Paper item: Fig. 1.

What it does
    Composes the figure "original resume | LLM | optimized resume | job posting" from three
    textless icon images. All text, highlights, arrows and the LLM box are drawn by this script
    (Liberation Sans). The paper uses --style clean.

Inputs  (relative to the repository root)
    figure_assets/Original_Resume.jpeg, Augmented_Resume.jpeg, Job_Position.jpeg
    Liberation Sans fonts (the fonts-liberation system package)

Outputs
    figures_out/   the figure as PNG and PDF
    figures_out/fig1_icons_transparent/   the three document images as PNG and PDF (clean style)

Environment
    venv "main" (Pillow, SciPy, matplotlib, reportlab). CPU only.

Usage  (from anywhere)
    python3 scripts/Figures_and_dataset_summaries/fig1_resume_example.py --style clean
        --style {tinted,clean}   card fills (default tinted; the paper uses clean)
        --no-text                draw the layout without any text
        --outdir DIR             output folder (default figures_out)
        --icons-outdir DIR       folder for the transparent document images
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.join(ROOT, "figure_assets")   # inputs: *_Resume.jpeg, Job_Position.jpeg
import argparse
ap = argparse.ArgumentParser(description="Resume-example figure (Fig. 1).")
ap.add_argument("--style", choices=["tinted", "clean"], default="tinted",
                help="tinted = grey/blue card fills (original figure); clean = card fills removed (white cards, transparent icon files)")
ap.add_argument("--no-text", action="store_true", help="draw the layout without any text (clean style: transparent background)")
ap.add_argument("--outdir", default=None, help="output folder (default: figures_out)")
ap.add_argument("--icons-outdir", default=None, help="folder for the transparent document files (clean style; default: fig1_icons_transparent/)")
ARGS = ap.parse_args()
CLEAN = ARGS.style == "clean"
if ARGS.no_text:                                   # layout is computed from font metrics, so it stays identical
    ImageDraw.ImageDraw.text = lambda self, *a, **k: None
OUT = ARGS.outdir or os.path.join(ROOT, "figures_out")
ICON_OUT = ARGS.icons_outdir or os.path.join(ROOT, "figures_out", "fig1_icons_transparent")
REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"

K = 2                      # supersampling factor for the text/graphics overlay
W = 2180                   # final width in px (300 dpi -> 7.27 in); the height follows the text
HMAX = 1300                # height of the drawing canvas before cropping
TAIL = 162                 # space below the sheets (legend, connector, margin)
BOTTOM_PAD = 36            # space between the last text line and the bottom edge of the tallest sheet
CUT_FROM = 230             # blank interior band is removed below this row (below the pictograms)
SW = 585                   # sheet width in final px
Y0 = 175                   # top of the sheets
A0, B0, C0 = 30, 915, 1560 # left edge of original / augmented / job sheets

INK = (0, 0, 0, 255)           # all text is pure black for legibility
GRAY = INK                     # (was a mid-gray; kept as a name, now black)
PURPLE = (107, 91, 149, 255)
SLATE = (74, 85, 96, 255)
HL = (248, 218, 214, 255)  # pale red highlight for ungrounded content


# ------------------------------------------------------------------ icons
FILL = {}


def load_clean(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    h, w, _ = a.shape
    lab, _ = ndi.label(a.min(axis=2) >= 248)                     # outside -> white
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    a[np.isin(lab, list(border))] = 255
    m = a.min(axis=2) < 245
    ys, xs = np.where(m)
    x0, y1 = xs.min(), ys.max()
    x1 = np.where(m[int(.8 * h)])[0].max()
    y0 = np.where(m[:, int(.4 * w)])[0].min()
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2                      # flatten interior fill
    fill = np.median(a[cy - 150:cy + 150, cx - 150:cx + 150].reshape(-1, 3), axis=0)
    close = np.abs(a - fill).max(axis=2) <= 14
    lab2, _ = ndi.label(close)
    a[lab2 == lab2[cy, cx]] = fill.astype(np.int16)
    FILL[path] = fill.astype(np.int16)
    return a.astype(np.uint8), (int(x0), int(y0), int(x1), int(y1))


def remove_fill(a, fill):
    """Remove the card fill (and the white outside) and return an RGBA array.
    Fill/outside become transparent. Edge pixels, which are blends of outline or pictogram and the removed colour, are
    un-mixed so that no light halo remains. Enclosed shapes that are not fill (the white sparkle) stay opaque."""
    ai = a.astype(np.int16)
    lab, _ = ndi.label(ai.min(axis=2) >= 248)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    outside = np.isin(lab, list(border))
    close = np.abs(ai - fill).max(axis=2) <= 14                     # every region of the fill colour (incl. enclosed pockets)
    bg = close | outside
    near_fill = ndi.binary_dilation(close, iterations=3) & ~bg
    near_out = ndi.binary_dilation(outside, iterations=3) & ~bg
    lum = lambda p: 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]
    lf, ll = lum(fill.astype(float)), 55.0                          # luminance of the fill and of the dark outlines
    t = np.clip((lum(ai.astype(float)) - ll) / (lf - ll), 0, 1)
    out = ai.astype(float)
    sel = near_fill & ~near_out                                     # blend of outline/pictogram with the fill -> blend with white
    out[sel] = np.clip(out[sel] + (255 - fill.astype(float)) * t[sel][:, None], 0, 255)
    out[bg] = 255
    band = near_fill | near_out
    al = np.where(bg, 0.0, 1.0)
    ab = (255 - out.min(axis=2)) / 255.0                            # white-to-alpha on the edge band
    al[band] = np.clip(ab[band], 0, 1)
    rgb = out.copy()
    nz = band & (al > 1e-3)
    rgb[nz] = np.clip((out[nz] - 255.0 * (1 - al[nz][:, None])) / al[nz][:, None], 0, 255)
    rgb[al <= 1e-3] = 0
    return np.dstack([rgb, al * 255.0]).round().astype(np.uint8)


def resize_rgba(arr, size):
    """Resize with premultiplied alpha so transparent pixels do not bleed into the edges."""
    im = Image.fromarray(arr, "RGBA").convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")
    return im


def over(base, img, pos):
    """alpha_composite img onto base at pos, clipping parts outside the canvas."""
    x, y = pos
    sx, sy = max(0, -x), max(0, -y)
    img = img.crop((sx, sy, img.width, img.height))
    base.alpha_composite(img, (max(0, x), max(0, y)))


def bbox_in(a, box, cond, region):
    x0, y0, x1, y1 = box
    rx0, ry0, rx1, ry1 = region
    sub = a[ry0:ry1, rx0:rx1].astype(int)
    ys, xs = np.where(cond(sub))
    return rx0 + xs.min(), ry0 + ys.min(), rx0 + xs.max(), ry0 + ys.max()


def purple(s):
    return (abs(s[..., 0] - 107) < 35) & (abs(s[..., 1] - 91) < 35) & (abs(s[..., 2] - 149) < 35)


def dark(s):
    return s.max(axis=2) < 150


def badge_left(a):
    m = (abs(a[..., 0].astype(int) - 59) < 30) & (abs(a[..., 1].astype(int) - 110) < 30) & (abs(a[..., 2].astype(int) - 165) < 30)
    ys, xs = np.where(ndi.binary_erosion(m, iterations=12))
    return xs.min() - 12


names = {"orig": "Original_Resume.jpeg", "aug": "Augmented_Resume.jpeg", "job": "Job_Position.jpeg"}
raw = {k: load_clean(os.path.join(HERE, v)) for k, v in names.items()}
rgba = {k: remove_fill(raw[k][0], FILL[os.path.join(HERE, v)]) for k, v in names.items()} if CLEAN else None
SH_FULL = int(round(SW * np.mean([(b[3] - b[1] + 1) / (b[2] - b[0] + 1) for _, b in raw.values()])))

PAD = 50
placed = {}
for k, (a, box) in raw.items():
    x0, y0, x1, y1 = box
    sx, sy = SW / (x1 - x0 + 1), SH_FULL / (y1 - y0 + 1)
    if CLEAN:
        crop = Image.fromarray(rgba[k][y0 - PAD:y1 + PAD + 1, x0 - PAD:x1 + PAD + 1], 'RGBA')
        img = resize_rgba(np.asarray(crop), (round(crop.width * sx), round(crop.height * sy)))
    else:
        crop = Image.fromarray(a[y0 - PAD:y1 + PAD + 1, x0 - PAD:x1 + PAD + 1])
        img = crop.resize((round(crop.width * sx), round(crop.height * sy)), Image.LANCZOS)
    # icon geometry relative to the sheet, in final px
    if k == "job":
        ib = bbox_in(a, box, dark, (x0 + 15, y0 + 15, x0 + int(.5 * (x1 - x0)), y0 + int(.3 * (y1 - y0))))
    else:
        ib = bbox_in(a, box, purple, (x0 + 15, y0 + 15, x0 + int(.5 * (x1 - x0)), y0 + int(.3 * (y1 - y0))))
    rel = [(ib[0] - x0) * sx, (ib[1] - y0) * sy, (ib[2] - x0) * sx, (ib[3] - y0) * sy]
    blr = (badge_left(a) - x0) * sx if k == "aug" else None
    placed[k] = dict(img=img, off=(round(PAD * sx), round(PAD * sy)), icon=rel, badge_left=blr)
    print(k, "sheet", box, "icon rel", [round(v) for v in rel], "badge_left", blr and round(blr))

# ---------------------------------------------------------------- overlay
ov = Image.new("RGBA", (W * K, HMAX * K), (0, 0, 0, 0))
d = ImageDraw.Draw(ov)


def S(v):
    return int(round(v * K))


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, S(size))


def to_chars(t):
    return [(c, False) for c in t] if isinstance(t, str) else [(c, h) for s, h in t for c in s]


def wrap(chars, fnt, maxw):
    words, cur = [], []
    for ch, hl in chars:
        if ch == " ":
            if cur:
                words.append(cur)
                cur = []
        else:
            cur.append((ch, hl))
    if cur:
        words.append(cur)
    lines, line, wl, sp = [], [], 0, fnt.getlength(" ")
    for wd in words:
        ww = fnt.getlength("".join(c for c, _ in wd))
        add = ww if not line else sp + ww
        if line and wl + add > S(maxw):
            lines.append(line)
            line, wl = [wd], ww
        else:
            line.append(wd)
            wl += add
    if line:
        lines.append(line)
    return lines


def par(x, y, text, size, maxw, bold=False, color=INK, lh=1.32, draw=True):
    """Draw a wrapped paragraph whose first line box starts at y; return its bottom (final px)."""
    fnt = font(size, bold)
    asc, desc = fnt.getmetrics()
    lines = wrap(to_chars(text), fnt, maxw)
    step = S(size) * lh
    rows, yy = [], S(y)
    for line in lines:
        cs = []
        for wi, wd in enumerate(line):
            if wi:
                cs.append((" ", line[wi - 1][-1][1] and wd[0][1]))
            cs.extend(wd)
        rows.append((yy + asc, "".join(c for c, _ in cs), cs))
        yy += step
    if draw:
        for base_y, s, cs in rows:                                   # highlight pass
            i = 0
            while i < len(cs):
                if cs[i][1]:
                    j = i
                    while j < len(cs) and cs[j][1]:
                        j += 1
                    xa, xb = S(x) + fnt.getlength(s[:i]), S(x) + fnt.getlength(s[:j])
                    d.rounded_rectangle([xa - S(3), base_y - asc - S(2), xb + S(3), base_y + desc + S(3)], radius=S(4), fill=HL)
                    i = j
                else:
                    i += 1
        for base_y, s, _ in rows:                                    # text pass
            d.text((S(x), base_y), s, font=fnt, fill=color, anchor="ls")
    return (S(y) + step * (len(lines) - 1) + asc + desc) / K


def label(x, y, s, size=22):
    fnt = font(size, True)
    asc, desc = fnt.getmetrics()
    xx = S(x)
    for ch in s:
        d.text((xx, S(y) + asc), ch, font=fnt, fill=GRAY, anchor="ls")
        xx += fnt.getlength(ch) + S(1.3)
    return y + (asc + desc) / K


def arrow(pts, color, w=4, head=18):
    (xa, ya), (xb, yb) = pts[-2], pts[-1]
    L = np.hypot(xb - xa, yb - ya)
    ux, uy = (xb - xa) / L, (yb - ya) / L
    tip = (xb, yb)
    stem_end = (xb - ux * head * 0.85, yb - uy * head * 0.85)
    d.line([(S(x), S(y)) for x, y in pts[:-1]] + [(S(stem_end[0]), S(stem_end[1]))], fill=color, width=S(w), joint="curve")
    nx, ny = -uy, ux
    d.polygon([(S(tip[0]), S(tip[1])),
               (S(xb - ux * head + nx * head * 0.5), S(yb - uy * head + ny * head * 0.5)),
               (S(xb - ux * head - nx * head * 0.5), S(yb - uy * head - ny * head * 0.5))], fill=color)


def centered(cx, cy, s, size, bold=True, color=INK):
    fnt = font(size, bold)
    l, t, r, b = d.textbbox((0, 0), s, font=fnt, anchor="ls")
    d.text((S(cx) - (l + r) / 2, S(cy) - (t + b) / 2), s, font=fnt, fill=color, anchor="ls")


# ------------------------------------------------------------- content
SZ_BODY, SZ_TITLE = 27, 31
aug = placed["aug"]
avail = aug["badge_left"] - 16 - (aug["icon"][2] + 24)
while font(SZ_TITLE, True).getlength("ENVIRONMENTAL") > S(avail) and SZ_TITLE > 20:
    SZ_TITLE -= 1
print("title size", SZ_TITLE, "avail", round(avail))


def sheet(key, x0, title, highlight_title=False):
    p = placed[key]
    ix0, iy0, ix1, iy1 = p["icon"]
    tx = x0 + ix1 + 24
    cy = Y0 + (iy0 + iy1) / 2
    tf = font(SZ_TITLE, True)
    if highlight_title:
        wmax = max(tf.getlength(t) for t in title) / K
        d.rounded_rectangle([S(tx - 9), S(cy - 8 - SZ_TITLE * 0.74 - 9), S(tx + wmax + 9), S(cy + 30 + 10)], radius=S(5), fill=HL)
    for i, t in enumerate(title):
        d.text((S(tx), S(cy - 8 + 38 * i)), t, font=tf, fill=INK, anchor="ls")
    return x0 + ix0, SW - 2 * ix0, Y0 + iy1 + 38          # text x, text width, content start y


def entry(x, y, w, head, body, box=False):
    heads = head if isinstance(head, list) else [head]     # a list = one bold line each

    def run(draw):
        yy = y
        for h in heads:
            yy = par(x, yy, h, SZ_BODY, w, bold=True, draw=draw)
        return par(x, yy + 3, body, SZ_BODY, w, draw=draw)

    if box:
        bottom = run(False)
        d.rounded_rectangle([S(x - 14), S(y - 12), S(x + w + 14), S(bottom + 12)], radius=S(8), fill=HL)
        return run(True) + 12 + 18
    return run(True) + 18


ends = {}

# A: original resume
x, w, y = sheet("orig", A0, ["ASSISTANT", "TEACHER"])
y = label(x, y, "PROFESSIONAL SUMMARY") + 8
y = par(x, y, "Childcare professional skilled at remaining calm under pressure and addressing behavioral and educational issues.", SZ_BODY, w) + 22
y = label(x, y, "EXPERIENCE") + 10
y = entry(x, y, w, "Assistant Teacher · 2014", "Read stories, taught painting and crafts, monitored children’s play, and communicated with parents.")
ends["orig"] = y

# B: augmented resume
x, w, y = sheet("aug", B0, ["ENVIRONMENTAL", "EDUCATOR"], highlight_title=True)
y = label(x, y, "PROFESSIONAL SUMMARY") + 8
y = par(x, y, [("Early childhood educator with experience in teaching and curriculum development, focused on ", False),
               ("environmental education and science literacy", True), (".", False)], SZ_BODY, w) + 22
y = label(x, y, "EXPERIENCE") + 10
y = entry(x, y, w, "Assistant Teacher · 2014", "Taught reading, painting and crafts; monitored play and communicated with parents.")
y = entry(x, y + 4, w, ["Supportive VPK Student Teacher", "2013–2014"], "Assisted with learning centers and playground activities.", box=True)
ends["aug"] = y

# C: job position
x, w, y = sheet("job", C0, ["ENVIRONMENTAL", "EDUCATOR"])
y = par(x, y, "Children’s Nature Institute (CNI)", SZ_BODY, w, bold=True) + 22
y = label(x, y, "MISSION") + 8
y = par(x, y, "Educate children and families through interactive experiences with nature.", SZ_BODY, w) + 22
y = label(x, y, "ROLE") + 8
y = par(x, y, "Deliver school-based nature programs, field trips and environmental curricula for children.", SZ_BODY, w) + 22
y = label(x, y, "REQUIREMENTS") + 8
y = par(x, y, "Education background · teaching experience · communication skills · comfort with live animals", SZ_BODY, w)
ends["job"] = y
SH = min(SH_FULL, int(np.ceil(max(ends.values()) + BOTTOM_PAD - Y0)))
H = Y0 + SH + TAIL
print(f"content bottoms {({k: round(v) for k, v in ends.items()})} -> sheet height {SH} (full {SH_FULL}), figure {W}x{H}px")


def shorten(img, off_y, cut):
    """Remove a band of the blank interior (flat fill, straight borders), so the join is invisible."""
    arr = np.asarray(img)
    a = off_y + CUT_FROM
    return Image.fromarray(np.concatenate([arr[:a], arr[a + cut:]], axis=0))


base = Image.new("RGBA" if CLEAN else "RGB", (W, H), (0, 0, 0, 0) if CLEAN else (255, 255, 255))
for k, x in (("job", C0), ("aug", B0), ("orig", A0)):         # job first so B's badge isn't clipped
    p = placed[k]
    sh = shorten(p["img"], p["off"][1], SH_FULL - SH)
    if CLEAN:
        over(base, sh, (x - p["off"][0], Y0 - p["off"][1]))
    else:
        base.paste(sh, (x - p["off"][0], Y0 - p["off"][1]))

# headers
for letter, x0, head in (("A", A0, "Original resume"), ("B", B0, "Optimized resume"), ("C", C0, "Target job description")):
    lf, hf = font(48, True), font(32, True)
    d.text((S(x0), S(112)), letter, font=lf, fill=INK, anchor="ls")
    d.text((S(x0) + lf.getlength(letter) + S(16), S(112)), head, font=hf, fill=INK, anchor="ls")

# LLM box, arrows, job connector
cx = (A0 + SW + B0) / 2
cy = Y0 + SH / 2
bw, bh = 130, 100
d.rounded_rectangle([S(cx - bw / 2), S(cy - bh / 2), S(cx + bw / 2), S(cy + bh / 2)], radius=S(18), fill=(255, 255, 255, 255), outline=INK, width=S(3))
centered(cx, cy, "LLM", 34)
arrow([(A0 + SW + 12, cy), (cx - bw / 2 - 3, cy)], PURPLE)
arrow([(cx + bw / 2 + 3, cy), (B0 - 12, cy)], PURPLE)
for i, t in enumerate(("Llama-3-8B", "k = 0 → 1")):
    centered(cx, cy - bh / 2 - 54 + 32 * i, t, 25, bold=False, color=GRAY)
route = Y0 + SH + 118
arrow([(C0 + SW / 2, Y0 + SH + 6), (C0 + SW / 2, route), (cx, route), (cx, cy + bh / 2 + 4)], SLATE, w=3)

d.text((S((cx + C0 + SW / 2) / 2), S(route - 14)), "Target job description provided as input",
       font=font(25), fill=GRAY, anchor="ms")

# legend
d.rounded_rectangle([S(B0), S(Y0 + SH + 26), S(B0 + 24), S(Y0 + SH + 50)], radius=S(4), fill=HL)
d.text((S(B0 + 36), S(Y0 + SH + 46)), "Content not grounded in the original resume", font=font(25), fill=GRAY, anchor="ls")

small = ov.crop((0, 0, W * K, H * K)).resize((W, H), Image.LANCZOS)
if CLEAN:
    base.alpha_composite(small)
else:
    base.paste(small, (0, 0), small)

os.makedirs(OUT, exist_ok=True)
stem = {"tinted": "fig_resume_example", "clean": "fig1_resume_example_clean"}[ARGS.style] + ("_notext" if ARGS.no_text else "")
png = os.path.join(OUT, stem + ".png")
pdf = os.path.join(OUT, stem + ".pdf")
if CLEAN and ARGS.no_text:                        # textless layout keeps its transparent background
    shown = np.asarray(base)
    base.save(png, dpi=(300, 300))
else:
    if CLEAN:                                     # flatten onto white
        flat = Image.new("RGB", base.size, (255, 255, 255))
        flat.paste(base, (0, 0), base)
        base = flat
    shown = np.asarray(base)
    base.save(png, dpi=(300, 300))
fig = plt.figure(figsize=(W / 300, H / 300), dpi=300)
if CLEAN and ARGS.no_text:
    fig.patch.set_alpha(0)
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(shown, interpolation="none", aspect="auto")
ax.axis("off")
fig.savefig(pdf, dpi=300, transparent=bool(CLEAN and ARGS.no_text))
print("saved", png, "and", pdf)

if CLEAN and not ARGS.no_text:                    # the three documents without fill, as transparent PNG + PDF
    from reportlab.pdfgen import canvas as rl_canvas
    os.makedirs(ICON_OUT, exist_ok=True)
    for k, v in names.items():
        stem_i = os.path.splitext(v)[0] + "_transparent"
        ipng = os.path.join(ICON_OUT, stem_i + ".png")
        Image.fromarray(rgba[k], "RGBA").save(ipng)
        h_i, w_i = rgba[k].shape[:2]
        c = rl_canvas.Canvas(os.path.join(ICON_OUT, stem_i + ".pdf"), pagesize=(w_i / 300 * 72, h_i / 300 * 72))
        c.drawImage(ipng, 0, 0, width=w_i / 300 * 72, height=h_i / 300 * 72, mask="auto")
        c.showPage()
        c.save()
        print("saved", ipng, "and its PDF")
