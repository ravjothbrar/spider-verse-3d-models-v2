#!/usr/bin/env python3
"""docs/spider-verse-models.pdf: every character down the page with name, front/side/back renders and the reference image. Needs reportlab."""
import io, json
from pathlib import Path
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
ROOT = Path(__file__).resolve().parent.parent; C = json.load(open(ROOT / "pipeline/characters.json")); W, H = A4; M, GAP, PER = 34, 8, 3
BG = (64, 66, 75)
pdf = canvas.Canvas(str(ROOT / "docs/spider-verse-models.pdf"), pagesize=A4); pdf.setTitle("Spider-Verse 3D Models")
row = (H - 2 * M - 34) / PER; cw = (W - 2 * M - 3 * GAP) / 4; ih = row - 52
def jpg(im): b = io.BytesIO(); im.save(b, "JPEG", quality=90); b.seek(0); return ImageReader(b)
def views(n):
    """The three renders, cropped together to one shared box so the scale matches."""
    ims = [Image.open(ROOT / f"docs/renders/{n}_{v}.jpg").convert("RGB") for v in ("front", "side", "back")]; bg = np.array(ims[0].getpixel((8, 8)), int); box = []
    for i in ims: m = np.abs(np.asarray(i, int) - bg).max(2) > 26; ys, xs = np.nonzero(m); box.append((np.percentile(xs, .01), np.percentile(ys, .01), np.percentile(xs, 99.99), np.percentile(ys, 99.99)))
    y0, y1 = min(b[1] for b in box) - 18, max(b[3] for b in box) + 18; half = max((b[2] - b[0]) / 2 for b in box) + 18; ar = cw / ih; h = max(y1 - y0, 2 * half / ar); w = h * ar; cy = (y0 + y1) / 2; out = []
    for i, b in zip(ims, box):
        cx = (b[0] + b[2]) / 2; o = Image.new("RGB", (round(w), round(h)), tuple(int(v) for v in bg)); o.paste(i, (round(w / 2 - cx), round(h / 2 - cy))); out.append(o)
    return out
for k, c in enumerate(C):
    if k % PER == 0:
        if k: pdf.showPage()
        pdf.setFont("Helvetica", 9); pdf.setFillGray(.45); pdf.drawString(M, H - M, "Spider-Verse 3D Models"); pdf.drawRightString(W - M, H - M, f"{k // PER + 1} / {-(-len(C) // PER)}")
    top = H - M - 22 - (k % PER) * row; pdf.setFillGray(.08); pdf.setFont("Helvetica-Bold", 16); pdf.drawString(M, top - 14, c["name"]); y = top - 24 - ih
    for i, im in enumerate(views(c["file"][:-4])):
        x = M + i * (cw + GAP); pdf.drawImage(jpg(im), x, y, cw, ih); pdf.setFont("Helvetica", 8); pdf.setFillGray(.4); pdf.drawCentredString(x + cw / 2, y - 11, ("Front", "Side", "Back")[i])
    r = Image.open(ROOT / "reference" / c["ref"]).convert("RGBA"); b = Image.new("RGBA", r.size, "white"); b.alpha_composite(r); r = b.convert("RGB"); s = min(cw / r.width, ih / r.height); x = M + 3 * (cw + GAP)
    pdf.drawImage(jpg(r), x + (cw - r.width * s) / 2, y + (ih - r.height * s) / 2, r.width * s, r.height * s); pdf.setStrokeGray(.8); pdf.setLineWidth(.6); pdf.rect(x, y, cw, ih); pdf.setFont("Helvetica", 8); pdf.setFillGray(.4); pdf.drawCentredString(x + cw / 2, y - 11, "Reference")
pdf.save()
