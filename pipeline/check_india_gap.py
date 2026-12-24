#!/usr/bin/env python3
"""Hand-to-waist clearance of indian_spiderman.glb. Usage: check_india_gap.py [glb] [min_mm=65]; exit 1 if either side is below.

Measures the REST pose (output of refine.py). The shipped model is posed by chars/indian_spiderman/pose.py, which checks the 3D clearance itself.

Horizontal (X) gap between body and arm in each 1 cm slice for y in [0.39, 0.72] (same definition as fix_indian_mesh.py),
plus the true 3D hand/forearm-to-body distance. Arms are separated by connectivity: slicing off y > 0.72 leaves them loose."""
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import load

path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / "models/indian_spiderman.glb")
need = float(sys.argv[2]) if len(sys.argv) > 2 else 65.0
g, acc = load(path); p = g["meshes"][0]["primitives"][0]
U, inv = np.unique(acc(p["attributes"]["POSITION"]), axis=0, return_inverse=True); W = inv.reshape(-1)[acc(p["indices"]).reshape(-1, 3)]
F = W[(U[W][:, :, 1] < .72).all(1)]
E = np.concatenate([F[:, :2], F[:, 1:]])
_, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (len(U),) * 2), directed=False)
used = np.unique(F); ids = lab[used]; big = [i for i in np.unique(ids) if (ids == i).sum() > 300]
cx = {i: U[used[ids == i], 0].mean() for i in big}
R, L = min(cx, key=cx.get), max(cx, key=cx.get); body = used[~np.isin(ids, [R, L])]
ok = cx[R] < -.12 and cx[L] > .12          # both arms must be separate pieces below y=0.72
# edge samples as well as vertices, so long triangles cannot hide a contact
T = np.concatenate([U[F].mean(1), U[F[:, :2]].mean(1), U[F[:, 1:]].mean(1)]); tl = lab[np.tile(F[:, 0], 3)]
cloud = lambda sel_v, sel_t: np.concatenate([U[sel_v], T[sel_t]]).astype(float)
B = cloud(body, ~np.isin(tl, [R, L]))
for name, i, s in (("right (-X)", R, -1), ("left  (+X)", L, 1)):
    A = cloud(used[ids == i], tl == i); gaps = []
    for y in np.arange(.39, .72, .01):
        a, b = A[(A[:, 1] >= y) & (A[:, 1] < y + .01), 0] * s, B[(B[:, 1] >= y) & (B[:, 1] < y + .01), 0] * s
        if len(a) and len(b): gaps.append((a.min() - b.max(), y))
    m, y = min(gaps); d = cKDTree(B).query(A)[0].min(); good = ok and m * 1000 >= need; ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name}: hand-waist gap {m * 1000:+.1f} mm at y={y:.2f} (3D distance {d * 1000:.1f} mm, need >= {need:g})")
sys.exit(not ok)
