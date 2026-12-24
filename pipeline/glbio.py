#!/usr/bin/env python3
"""In-place GLB editing: swap textures / nudge vertices without touching topology or UVs.

    g = GLB("../models/x.glb")
    albedo = g.image("albedo")            # HxWx3 uint8 ('albedo','normal','orm','emissive')
    m = g.raster()                        # per-texel 'pos','nrm' (float32 HxWx3, object space, Y up, +Z front), 'mask'
    g.set_image("albedo", arr); g.set_positions(P)   # P = welded (see g.weld) or raw; recomputes normals + tangents
    g.save(path)
CLI: glbio.py fix-tangents file.glb ...    repair zero-length tangents
     glbio.py unfold file.glb ...          flatten folded sliver triangles (black specks)
"""
import io, json, struct, sys
from pathlib import Path
import numpy as np
from PIL import Image

DT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


class GLB:
    def __init__(self, path):
        d = Path(path).read_bytes(); n = struct.unpack_from("<I", d, 12)[0]
        self.j = json.loads(d[20:20 + n]); b = d[28 + n:]
        self.views = [bytearray(b[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]) for v in self.j["bufferViews"]]
        p = self.j["meshes"][0]["primitives"]; assert len(p) == 1; self.prim = p[0]
        at = p[0]["attributes"]
        self.P, self.N, self.UV, self.T = (self._acc(at[k]).copy() for k in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT"))
        self.F = self._acc(p[0]["indices"]).reshape(-1, 3).astype(np.int64)
        U, i = np.unique(self.P, axis=0, return_inverse=True)
        self.weld = i.reshape(-1); self.U = U          # raw vertex -> welded vertex id; welded positions
        m = self.j["materials"][0]; pb = m["pbrMetallicRoughness"]
        self.slot = {k: self.j["textures"][t["index"]]["source"] for k, t in dict(albedo=pb.get("baseColorTexture"), orm=pb.get("metallicRoughnessTexture"),
                     normal=m.get("normalTexture"), emissive=m.get("emissiveTexture")).items() if t}

    def _acc(self, i):
        a = self.j["accessors"][i]; dt, c = DT[a["componentType"]], NC[a["type"]]
        return np.frombuffer(self.views[a["bufferView"]], dt, a["count"] * c, a.get("byteOffset", 0)).reshape(-1, c)

    def _put(self, i, x):
        a = self.j["accessors"][i]; x = np.ascontiguousarray(x, DT[a["componentType"]]); o = a.get("byteOffset", 0)
        assert x.shape == (a["count"], NC[a["type"]])
        self.views[a["bufferView"]][o:o + x.nbytes] = x.tobytes()

    def image(self, k):
        return np.asarray(Image.open(io.BytesIO(self.views[self.j["images"][self.slot[k]]["bufferView"]])).convert("RGB")).copy()

    def set_image(self, k, arr):
        f = io.BytesIO(); Image.fromarray(np.asarray(arr, np.uint8)).save(f, "PNG", optimize=True)
        im = self.j["images"][self.slot[k]]; im["mimeType"] = "image/png"; self.views[im["bufferView"]] = bytearray(f.getvalue())

    def set_positions(self, P):
        P = np.asarray(P, np.float32)
        if len(P) == len(self.U) and len(P) != len(self.P): P = P[self.weld]
        self.P = P; W = self.weld[self.F]; tri = P[self.F].astype(float)
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n = np.zeros((len(self.U), 3))
        e = [unit(tri[:, (k + 1) % 3] - tri[:, k]) for k in range(3)]; fu = unit(fn)
        for k in range(3):                                   # angle-weighted, shared across UV seams
            ang = np.arccos(np.clip((e[k] * -e[k - 1]).sum(1), -1, 1)); np.add.at(n, W[:, k], fu * ang[:, None])
        self.N = unit(n)[self.weld].astype(np.float32); self.tangents()

    def tangents(self):
        t = self.T[:, :3].astype(float); uv = self.UV[self.F].astype(float); tri = self.P[self.F].astype(float)
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]; d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        tt = unit((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * np.sign(det)[:, None]) * np.linalg.norm(np.cross(e1, e2), axis=1)[:, None]
        acc = np.zeros_like(t)
        for k in range(3): np.add.at(acc, self.F[:, k], tt)
        self._finish(acc, np.ones(len(t), bool))

    def _finish(self, acc, sel):
        n = self.N.astype(float); t = acc - n * (acc * n).sum(1, keepdims=True)
        bad = np.linalg.norm(t, axis=1) < 1e-12
        alt = np.cross(n, np.where(np.abs(n[:, :1]) > .9, [[0., 1, 0]], [[1., 0, 0]])); t[bad] = alt[bad]
        self.T[sel, :3] = unit(t)[sel]

    def fix_tangents(self):
        bad = np.abs(np.linalg.norm(self.T[:, :3], axis=1) - 1) > .02
        good = self.T[:, :3].astype(float); good[bad] = 0
        for k in range(3):
            for q in (1, 2):
                a, b = self.F[:, k], self.F[:, (k + q) % 3]; s = bad[a] & ~bad[b]; np.add.at(good, a[s], self.T[b[s], :3].astype(float))
        self._finish(good, bad); return int(bad.sum())

    def folded(self):
        """Faces whose winding opposes their own vertex normals (folded slivers: render as black specks, pinholes if back faces are culled)."""
        t = self.P[self.F].astype(float); n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); return (n * self.N[self.F].mean(1)).sum(1) < 0

    def unfold(self, it=240, cap=.0015):
        """Relax only the vertices of folded faces towards their neighbours until each face agrees with its (unchanged) normals. Topology, UVs and
        normals stay; moves are capped (metres); a vertex is put back if moving it did not reduce the folds around it."""
        from scipy.sparse import coo_matrix, diags
        W = self.weld[self.F]; n = len(self.U); P0 = np.zeros((n, 3)); P0[self.weld] = self.P; P = P0.copy(); R = unit(self.N[self.F].astype(float).mean(1))
        E = np.vstack([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]); E = np.vstack([E, E[:, ::-1]]); A = (coo_matrix((np.ones(len(E)), E.T), (n, n)).tocsr() > 0).astype(float); L = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        def cos(P): t = P[W]; f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); return (unit(f) * R).sum(1), np.linalg.norm(f, axis=1) / 2
        def count(x): return np.bincount(W.ravel(), np.repeat(x, 3), n)
        c0, a0 = cos(P); best, bn = P.copy(), (c0 < 0).sum()
        for k in range(it):
            c, _ = cos(P); bad = c < .08
            if not (c < 0).any(): break
            v = np.unique(W[bad]); d = P[v] + .5 * ((L[v] @ P) - P[v]) - P0[v]; l = np.linalg.norm(d, axis=1, keepdims=True); P[v] = P0[v] + d * np.minimum(1, cap / np.maximum(l, 1e-12))
        for _ in range(6):                                                       # undo moves that made matters worse
            c, ar = cos(P); w = count((c < 0) * (ar + 1e-9)) > count((c0 < 0) * (a0 + 1e-9)) + 1e-12
            if not w.any(): break
            P[w] = P0[w]
        before = int((c0 < 0).sum()); self.P = P[self.weld].astype(np.float32); c, ar = cos(P)
        return before, int(self.folded().sum()), float(np.linalg.norm(P - P0, axis=1).max() * 1000), int((np.abs(P - P0).sum(1) > 0).sum()), a0[c0 < 0].sum() * 1e6, ar[c < 0].sum() * 1e6

    def raster(self, size=None):
        """Per-texel object-space pos/normal/tangent/face id via barycentric rasterisation (numpy; ~10 s at 2K)."""
        s = size or self.image("albedo").shape[0]
        uv = self.UV * s - .5; fid = np.full((s, s), -1, np.int32); bc = np.zeros((s, s, 3), np.float32)
        for f, (a, b, c) in enumerate(uv[self.F]):
            x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int), 0); x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int), s - 1)
            d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(d) < 1e-12 or x1 < x0 or y1 < y0: continue
            X, Y = np.arange(x0, x1 + 1)[None], np.arange(y0, y1 + 1)[:, None]
            v = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / d; w = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / d; u = 1 - v - w
            m = (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4)
            if m.any():
                yy, xx = np.nonzero(m); fid[yy + y0, xx + x0] = f; bc[yy + y0, xx + x0] = np.stack([u, v, w], -1)[m]
        mask = fid >= 0; out = dict(fid=fid, mask=mask); I = self.F[fid[mask]]; B = bc[mask][..., None]
        for k, A in (("pos", self.P), ("nrm", self.N), ("tan", self.T[:, :3])):
            o = np.zeros((s, s, 3), np.float32); o[mask] = (A[I] * B).sum(1); out[k] = o
        out["nrm"] = unit(out["nrm"]).astype(np.float32); return out

    @staticmethod
    def dilate(img, mask):
        """Fill texels outside UV islands from the nearest island texel (call before set_image)."""
        from scipy.ndimage import distance_transform_edt
        i = distance_transform_edt(~mask, return_distances=False, return_indices=True); return img[i[0], i[1]]

    def save(self, path):
        at = self.prim["attributes"]
        for k, x in (("POSITION", self.P), ("NORMAL", self.N), ("TANGENT", self.T)): self._put(at[k], x)
        a = self.j["accessors"][at["POSITION"]]; a["min"], a["max"] = self.P.min(0).tolist(), self.P.max(0).tolist()
        b = bytearray()
        for v, d in zip(self.j["bufferViews"], self.views):
            v["byteOffset"], v["byteLength"] = len(b), len(d); b += d; b += b"\0" * (-len(b) % 4)
        self.j["buffers"] = [{"byteLength": len(b)}]; js = json.dumps(self.j, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
        Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(b)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(b), b"BIN\0") + b)


if __name__ == "__main__" and sys.argv[1:2] == ["fix-tangents"]:
    for p in sys.argv[2:]:
        g = GLB(p); print(p, "fixed", g.fix_tangents()); g.save(p)
if __name__ == "__main__" and sys.argv[1:2] == ["unfold"]:
    for p in sys.argv[2:]:
        g = GLB(p); print(p, "folded %d -> %d, max move %.2f mm, %d vertices, area %.1f -> %.1f mm2" % g.unfold()); g.save(p)
