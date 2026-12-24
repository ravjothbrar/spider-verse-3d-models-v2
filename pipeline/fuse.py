"""fuse(g, parts): boolean-union plain solids into a GLB (pipeline/glbio.GLB) and give each a flat colour from a free patch of its atlas.
parts = {name: (Manifold, (r, g, b), metallic, roughness)}. UVs, normals and tangents of the original surface are preserved."""
import cv2, numpy as np, manifold3d as mf
from scipy.ndimage import distance_transform_edt
from glbio import unit
M = mf.Manifold

def creased(P, F, deg=32):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); u = unit(fn); W = np.unique(P, axis=0, return_inverse=True)[1].reshape(-1)[F]; cos = np.cos(np.radians(deg)); N = np.zeros((len(F), 3, 3)); at = {}
    for f, w in enumerate(W):
        for v in w: at.setdefault(v, []).append(f)
    for f, w in enumerate(W):
        for c, v in enumerate(w): q = np.array(at[v]); q = q[u[q] @ u[f] > cos]; N[f, c] = fn[q].sum(0)
    return unit(N)

def fresh(v): q = v.to_mesh(); return M(mf.Mesh(np.asarray(q.vert_properties)[:, :3].astype(np.float32), np.asarray(q.tri_verts).astype(np.uint32))).as_original()

def fuse(g, parts):
    nw = len(g.U); first = np.full(nw, -1); first[g.weld[::-1]] = np.arange(len(g.P))[::-1]; dup = np.nonzero(first[g.weld] != np.arange(len(g.P)))[0]; pos = np.zeros((nw, 3), np.float32); pos[g.weld] = g.P
    prop = np.hstack([pos[g.weld], g.N, g.UV, g.T]).astype(np.float32); body = M(mf.Mesh(prop, g.F.astype(np.uint32), merge_from_vert=dup.astype(np.uint32), merge_to_vert=first[g.weld[dup]].astype(np.uint32)))
    assert body.status() == mf.Error.NoError, body.status(); body = body.as_original(); bid = body.original_id(); add = {k: fresh(v[0]) for k, v in parts.items()}; ids = {v.original_id(): k for k, v in add.items()}; res = body
    for v in add.values(): assert v.status() == mf.Error.NoError and v.num_tri(); res = res + v
    res = res.simplify(1.5e-5); pcs = sorted(res.decompose(), key=lambda q: -q.num_tri()); print("pieces", [q.num_tri() for q in pcs][:8]); m = pcs[0].to_mesh(); V, F = np.asarray(m.vert_properties), np.asarray(m.tri_verts).astype(int); oid = np.zeros(len(F), int)
    for i, o in enumerate(m.run_original_id): oid[m.run_index[i] // 3:m.run_index[i + 1] // 3] = o
    im = {k: g.image(k) for k in g.slot}; S = im["albedo"].shape[0]; mask = np.zeros((S, S), np.uint8); sw = {}
    for t in (g.UV[g.F] * S).round().astype(np.int32): cv2.fillConvexPoly(mask, t, 1)
    dist = distance_transform_edt(np.pad(mask, 1, constant_values=1) == 0)[1:-1, 1:-1]
    for k, (_, col, me, ro) in parts.items():
        y, x = np.unravel_index(dist.argmax(), dist.shape); e = int(min(dist[y, x] * .68, S / 40)); assert e >= S // 300, e
        for c, v in dict(albedo=col, normal=(128, 128, 255), orm=(255, ro * 255, me * 255), emissive=(0, 0, 0)).items():
            if c in im: f = im[c].shape[0] / S; im[c][int((y - e) * f):int((y + e) * f), int((x - e) * f):int((x + e) * f), :3] = np.round(v)
        sw[k] = ((x + .5) / S, (y + .5) / S, e * .4 / S); Y, X = np.ogrid[:S, :S]; dist = np.minimum(dist, np.maximum(np.hypot(Y - y, X - x) - 1.5 * e, 0)); print("swatch", k, x, y, e)
    for k, v in im.items(): g.set_image(k, v)
    old = oid == bid; P = V[:, :3]; K = F[~old]; n = creased(P, K).reshape(-1, 3); p = P[K].reshape(-1, 3); q = np.repeat(np.array([sw[ids[o]] for o in oid[~old]]), 3, 0); r = np.arange(len(p))
    ax = np.repeat(np.abs(n.reshape(-1, 3, 3).sum(1)).argmax(1), 3); uv = q[:, :2] + np.clip(np.stack([p[r, (ax + 1) % 3], p[r, (ax + 2) % 3]], 1) / 1.2, -1, 1) * q[:, 2:3]
    t = np.eye(3)[(ax + 1) % 3]; t = unit(t - n * (t * n).sum(1, keepdims=True)); X, inv = np.unique(np.hstack([p, n, uv, t, np.ones((len(p), 1))]).astype(np.float32), axis=0, return_inverse=True)
    use, fi = np.unique(F[old], return_inverse=True); O = V[use].copy(); O[:, 3:6] = unit(O[:, 3:6]); O[:, 8:11] = unit(O[:, 8:11] - O[:, 3:6] * (O[:, 8:11] * O[:, 3:6]).sum(1, keepdims=True)); O[:, 11] = np.where(O[:, 11] < 0, -1, 1)
    A = np.vstack([O, X]).astype(np.float32); I = np.vstack([fi.reshape(-1, 3), inv.reshape(-1, 3) + len(O)]).astype(np.uint32); at = g.prim["attributes"]; g.P, g.N, g.UV, g.T = A[:, :3], A[:, 3:6], A[:, 6:8], A[:, 8:12]
    for i, x in ((at["POSITION"], g.P), (at["NORMAL"], g.N), (at["TEXCOORD_0"], g.UV), (at["TANGENT"], g.T), (g.prim["indices"], I.reshape(-1, 1))):
        c = g.j["accessors"][i]; c["count"] = len(x); c["byteOffset"] = 0; c["componentType"] = 5125 if x.dtype == np.uint32 else 5126; g.views[c["bufferView"]] = bytearray(np.ascontiguousarray(x).tobytes()); g.j["bufferViews"][c["bufferView"]].pop("byteStride", None)
    for k in ("TEXCOORD_0", "NORMAL", "TANGENT"): [g.j["accessors"][at[k]].pop(z, None) for z in ("min", "max")]
    print("faces", len(I), "new", len(K))
