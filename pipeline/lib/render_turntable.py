#!/usr/bin/env python3
"""Render a studio turnaround + closeup comparison sheet for a packaged GLB.

Usage:
    python render_turntable.py <glb_path> <ref_png> <out_png>
        [--samples 32] [--extra-zoom ymin ymax xmin xmax]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

from blender_lock import run_blender

BG_RGB = (27, 30, 38)  # #1B1E26
PANEL_W = 640
PANEL_H = 800


def _load_font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _fit_reference_panel(ref_path: Path, width: int, height: int) -> Image.Image:
    """Place the original reference image centered & height-matched on studio bg."""
    canvas = Image.new("RGB", (width, height), BG_RGB)
    img = Image.open(ref_path).convert("RGBA")
    # Crop transparent border if RGBA alpha exists so character height matches rendered framing.
    alpha = img.getchannel("A")
    bbox = alpha.getbbox()
    if bbox is not None:
        img = img.crop(bbox)
    # Composite onto BG_RGB.
    bg_crop = Image.new("RGBA", img.size, (*BG_RGB, 255))
    comp = Image.alpha_composite(bg_crop, img).convert("RGB")
    target_h = int(height * 0.86)
    target_w = int(width * 0.90)
    scale = min(target_w / max(comp.width, 1), target_h / max(comp.height, 1))
    nw = max(1, int(round(comp.width * scale)))
    nh = max(1, int(round(comp.height * scale)))
    resized = comp.resize((nw, nh), Image.LANCZOS)
    ox = (width - nw) // 2
    oy = (height - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas


def _add_label(panel: Image.Image, text: str, font: ImageFont.ImageFont) -> Image.Image:
    out = panel.copy()
    draw = ImageDraw.Draw(out)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 12, 7
    x0, y0 = 14, 14
    draw.rounded_rectangle(
        [x0, y0, x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y],
        radius=6,
        fill=(14, 16, 22),
        outline=(70, 78, 96),
        width=1,
    )
    draw.text((x0 + pad_x, y0 + pad_y - bbox[1]), text, fill=(238, 242, 248), font=font)
    return out


def _compose_sheet(
    ref_png: Path,
    render_dir: Path,
    out_png: Path,
    extra_zoom: list[float] | None,
) -> None:
    font = _load_font(20)
    panels: list[Image.Image] = [
        _add_label(_fit_reference_panel(ref_png, PANEL_W, PANEL_H), "Reference", font),
        _add_label(Image.open(render_dir / "front_0.png").convert("RGB"), "Front 0°", font),
        _add_label(Image.open(render_dir / "front_right_35.png").convert("RGB"), "Front-Right 35°", font),
        _add_label(Image.open(render_dir / "right_90.png").convert("RGB"), "Right 90°", font),
        _add_label(Image.open(render_dir / "back_180.png").convert("RGB"), "Back 180°", font),
        _add_label(Image.open(render_dir / "left_270.png").convert("RGB"), "Left 270°", font),
        _add_label(Image.open(render_dir / "front_left_325.png").convert("RGB"), "Front-Left 325°", font),
        _add_label(Image.open(render_dir / "hero_closeup.png").convert("RGB"), "Head / Torso Closeup", font),
    ]
    if extra_zoom is not None:
        ymin, ymax, xmin, xmax = extra_zoom
        lbl = f"Zoom y[{ymin:.2f},{ymax:.2f}] x[{xmin:.2f},{xmax:.2f}]"
        panels.append(_add_label(Image.open(render_dir / "extra_zoom.png").convert("RGB"), lbl, font))

    if len(panels) == 9:
        cols, rows = 3, 3
    else:
        cols, rows = 4, 2

    gap = 6
    sheet_w = cols * PANEL_W + (cols + 1) * gap
    sheet_h = rows * PANEL_H + (rows + 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 18, 24))
    for i, p in enumerate(panels):
        r = i // cols
        c = i % cols
        sheet.paste(p, (gap + c * (PANEL_W + gap), gap + r * (PANEL_H + gap)))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    print(f"[turntable] Saved composite sheet: {out_png} ({sheet_w}x{sheet_h})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb_path", type=Path)
    parser.add_argument("ref_png", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--extra-zoom",
        nargs=4,
        type=float,
        metavar=("YMIN", "YMAX", "XMIN", "XMAX"),
        default=None,
        help="Optional extra closeup panel bounds in glTF Y-up meters",
    )
    args = parser.parse_args()

    glb_path = args.glb_path.resolve()
    ref_png = args.ref_png.resolve()
    out_png = args.out_png.resolve()

    tmp_dir = Path(tempfile.mkdtemp(prefix="turntable_"))
    try:
        blender_args: list[str | int | float] = [
            glb_path,
            tmp_dir,
            args.samples,
            PANEL_W,
            PANEL_H,
        ]
        if args.extra_zoom is not None:
            blender_args.extend(args.extra_zoom)

        run_blender(LIB_DIR / "_blender_render.py", blender_args, threads=2, check=True)
        _compose_sheet(ref_png, tmp_dir, out_png, args.extra_zoom)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
