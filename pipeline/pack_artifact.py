#!/usr/bin/env python3
"""Step 3: pack meshes, WebP textures and reference thumbnails from the cache into viewer/index.html (one offline file).

Usage: pack_artifact.py [--check]     --check: exit 1 if viewer/index.html was built from other GLBs than the current ones
"""
import base64, hashlib, io, json, os, re, sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = Path(os.environ.get("VIEWER_CACHE", HERE / ".cache"))
OUT = ROOT / "viewer" / "index.html"
CHARS = json.loads((HERE / "characters.json").read_text())
LIMIT_MB = 5.0
# albedo, normal, orm/emissive, reference WebP quality; the first profile that fits is used
PROFILES = [(88, 88, 80, 82), (84, 84, 76, 80), (80, 80, 72, 78), (76, 76, 68, 76), (70, 70, 62, 72), (62, 62, 55, 70)]

digest = lambda c: hashlib.sha256((ROOT / "models" / c["file"]).read_bytes()).hexdigest()[:16]
b64 = lambda b: base64.b64encode(b).decode()


def webp(im, q):
    f = io.BytesIO(); im.save(f, "WEBP", quality=q, method=6); return b64(f.getvalue())


def reference(c):
    im = Image.open(ROOT / "reference" / c["ref"]).convert("RGBA")
    if (box := c.get("refCrop")): im = im.crop([round(v * s) for v, s in zip(box, im.size * 2)])
    bg = Image.new("RGBA", im.size, (236, 238, 243, 255)); bg.alpha_composite(im); im = bg.convert("RGB")
    im.thumbnail((400, 440), Image.Resampling.LANCZOS); return im


def entry(c, q):
    info = json.loads((CACHE / f"{c['id']}.json").read_text()); tex = lambda n: Image.open(CACHE / f"{c['id']}.{n}.png")
    e = {k: c[k] for k in ("id", "name", "note", "accent", "thumb", "detail", "views")}
    e.update(tris=f"{info['src_tris']:,}", sizeMb=f"{info['src_bytes'] / 1e6:.1f}", previewTris=f"{info['audit']['tris']:,}", emissiveStrength=info["emissive_strength"], src=digest(c),
             mesh=b64((CACHE / f"{c['id']}.mesh.gz").read_bytes()), albedo=webp(tex("albedo"), q[0]), normal=webp(tex("normal"), q[1]), orm=webp(tex("orm"), q[2]),
             emissive=webp(tex("emissive"), q[2]) if np.asarray(tex("emissive")).max() > 4 else "", ref=webp(reference(c), q[3]))
    return e


def main():
    if "--check" in sys.argv:
        built = dict(re.findall(r'"id":"([^"]+)".{0,3000}?"src":"([0-9a-f]{16})"', OUT.read_text()))
        stale = [c["id"] for c in CHARS if built.get(c["id"]) != digest(c)]
        print("stale: " + ", ".join(stale) if stale else "viewer is up to date"); sys.exit(bool(stale))
    template = (HERE / "viewer_template.html").read_text(); mark = "/*__SPIDER_DATA__*/"
    assert template.count(mark) == 1 and template.rstrip().endswith("</html>")
    for q in PROFILES:
        data = [entry(c, q) for c in CHARS]
        html = template.replace(mark, json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")); mb = len(html.encode()) / 1e6
        print(f"quality {q}: {mb:.2f} MB")
        if mb <= LIMIT_MB: break
    OUT.parent.mkdir(exist_ok=True); OUT.write_text(html)
    keys = ("mesh", "albedo", "normal", "orm", "emissive", "ref"); print(f"\n{'KB':18}" + "".join(f"{k:>9}" for k in keys))
    for e in data: print(f"{e['id']:18}" + "".join(f"{len(e[k]) / 1024:9.0f}" for k in keys))
    print(f"\nwrote {OUT} ({mb:.2f} MB)")


main()
