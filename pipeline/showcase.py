#!/usr/bin/env python3
"""Front, side and back renders for the README and PDF: showcase.py [name ...] -> docs/renders/<name>_{front,side,back}.jpg
All three views of a character share one scale; the frame fits its full extent (blades, arms, glider)."""
import subprocess, sys, tempfile
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); from glbio import GLB
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "docs/renders"; VIEWS = dict(front=0, side=90, back=180)
for name in sys.argv[1:] or sorted(p.stem for p in (ROOT / "models").glob("*.glb")):
    P = GLB(ROOT / f"models/{name}.glb").P; lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2; h = float(max(hi - lo) * 1.12); OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        shots = [f"{a},{c[1]:.4f},{h:.4f},{c[0]:.4f},0,{c[2]:.4f}" for a in VIEWS.values()]
        subprocess.run(["blender", "-b", "-P", str(ROOT / "pipeline/render_views.py"), "--", str(ROOT / f"models/{name}.glb"), f"{t}/s.png", *shots, "--res", "1000", "--aspect", "1", "--spp", "96", "--threads", "2", "--cols", "3"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        im = Image.open(f"{t}/s.png").convert("RGB")
        for i, v in enumerate(VIEWS): im.crop((i * 1000, 0, i * 1000 + 1000, 1000)).save(OUT / f"{name}_{v}.jpg", quality=92)
    print(name, flush=True)
