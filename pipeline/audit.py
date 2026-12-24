#!/usr/bin/env python3
"""Audit GLBs (tris, watertightness, tangents, feet at y=0, components). Usage: audit.py [glb ...]; exit 1 on failure."""
import json, struct, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MODELS = Path(__file__).resolve().parent.parent / "models"
DT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load(path):
    d = Path(path).read_bytes()
    n = struct.unpack_from("<I", d, 12)[0]
    g = json.loads(d[20:20 + n]); b = d[28 + n:]

    def acc(i):
        a = g["accessors"][i]; v = g["bufferViews"][a["bufferView"]]
        dt, c = DT[a["componentType"]], NC[a["type"]]
        assert v.get("byteStride", 0) in (0, np.dtype(dt).itemsize * c), "interleaved"
        off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(b, dt, a["count"] * c, off).reshape(-1, c)
    return g, acc


def audit(path):
    name = Path(path).stem
    g, acc = load(path)
    prims = [p for m in g["meshes"] for p in m["primitives"]]
    P, F, o, tan = [], [], 0, True
    for p in prims:
        v = acc(p["attributes"]["POSITION"]); P.append(v); F.append(acc(p["indices"]).reshape(-1, 3).astype(np.int64) + o); o += len(v)
        if "TANGENT" not in p["attributes"]: tan = False
        else:
            t = acc(p["attributes"]["TANGENT"]); tan &= bool(np.isfinite(t).all() and np.abs(np.linalg.norm(t[:, :3], axis=1) - 1).max() < .02)
    P, F = np.concatenate(P), np.concatenate(F)
    U, inv = np.unique(P, axis=0, return_inverse=True)      # exact weld of UV-seam duplicates
    W = inv.reshape(-1)[F]
    degen = int(((W[:, 0] == W[:, 1]) | (W[:, 1] == W[:, 2]) | (W[:, 0] == W[:, 2])).sum())
    E = np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]])
    _, c = np.unique(np.sort(E, 1), axis=0, return_counts=True)
    _, dc = np.unique(E, axis=0, return_counts=True)        # repeated directed edge = flipped winding
    _, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (len(U),) * 2), directed=False)
    comps = np.sort(np.bincount(lab[W[:, 0]]))[::-1]; comps = comps[comps > 0]
    a, b, cc = (U[W[:, i]].astype(float) for i in range(3))
    N = np.concatenate([acc(p["attributes"]["NORMAL"]) for p in prims]); fn = np.cross(b - a, cc - a); fold = (fn * N[F].mean(1)).sum(1) < 0      # slivers folded against their normals (black specks)
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, cc)).sum() / 6)
    transforms = [k for n in g["nodes"] for k in ("matrix", "rotation", "scale", "translation") if k in n]
    r = dict(name=name, tris=len(F), boundary=int((c == 1).sum()), nonmanifold=int((c > 2).sum()), flipped=int((dc > 1).sum()),
             degenerate=degen, folded=int(fold.sum()), folded_mm2=round(float(np.linalg.norm(fn[fold], axis=1).sum() / 2 * 1e6), 1), tangents=tan, min_y=round(float(U[:, 1].min()), 5), height=round(float(np.ptp(U[:, 1])), 3), volume=round(vol, 4),
             components=len(comps), comp_faces=comps[:6].tolist(), images=len(g.get("images", [])), node_transforms=transforms)
    fail = [k for k in ("boundary", "nonmanifold", "flipped", "degenerate") if r[k]]
    if not 80000 <= len(F) <= 90000: fail.append("tris")
    if not tan: fail.append("tangents")
    if abs(r["min_y"]) > .002: fail.append("feet")
    if vol <= 0: fail.append("volume")
    if name == "the_spot" and len(comps) != 2: fail.append("components")
    r["fail"] = fail
    return r


if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(map(str, MODELS.glob("*.glb")))
    with ProcessPoolExecutor(3) as ex: rs = list(ex.map(audit, paths))
    for r in rs: print("FAIL" if r["fail"] else "ok  ", json.dumps(r))
    sys.exit(any(r["fail"] for r in rs))
