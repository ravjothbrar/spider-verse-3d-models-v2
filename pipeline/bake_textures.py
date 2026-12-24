#!/usr/bin/env python3
"""Step 2: unwrap the decimated mesh, quantise + audit it, transfer the source maps onto it.

<cache>/<id>.lo.npz + models/<id>.glb -> <cache>/<id>.{mesh.gz,albedo.png,normal.png,orm.png,emissive.png,json}
Usage: bake_textures.py <id>      exit code 1 if the quantised mesh fails the audit
"""
import gzip, json, os, struct, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import xatlas
from glbio import GLB, unit

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("VIEWER_CACHE", HERE / ".cache"))
ALBEDO, AUX, BAKE = 768, 512, 1536
FACE_TEXELS = 3.0                       # linear texel density boost inside the "face" sphere of characters.json


def pack(Q, F, loose, tpu, brute):
    """xatlas charts for the mesh; faces flagged in `loose` become charts of their own."""
    a = xatlas.Atlas(); lf = F[loose].reshape(-1); a.add_mesh(Q.astype(np.float32), F[~loose].astype(np.uint32))
    if len(lf): a.add_mesh(Q[lf].astype(np.float32), np.arange(len(lf), dtype=np.uint32).reshape(-1, 3))
    co = xatlas.ChartOptions(); co.max_cost = 4; co.max_iterations = 4
    po = xatlas.PackOptions(); po.texels_per_unit = tpu; po.padding = 2; po.bilinear = False; po.bruteForce = brute
    a.generate(co, po); v, i, uv = a[0]; G = np.empty_like(F); G[~loose] = i
    if len(lf): v2, i2, uv2 = a[1]; G[loose] = i2.astype(np.int64) + len(v); v = np.r_[v, lf[v2]]; uv = np.r_[uv, uv2]
    return a, v.astype(np.int64), G, uv * (1 - 4 / ALBEDO) + 2 / ALBEDO


def overlaps(F, UV):
    """Faces whose texels were claimed by a non-adjacent face (some charts fold over themselves)."""
    fid, _ = raster(UV, F, BAKE); bad = np.zeros(len(F), bool)
    for w in ([1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]):
        q = (np.einsum("k,fkd->fd", np.array(w) / sum(w), UV[F]) * BAKE).astype(int).clip(0, BAKE - 1); f = fid[q[:, 1], q[:, 0]]
        bad |= (f >= 0) & ~(F[f][:, :, None] == F[:, None, :]).any((1, 2))
    return bad


def unwrap(P, F, face):
    c, r = np.array(face[:3]), face[3]   # as in decimate_all.py: inflating the face before the unwrap gives it more of the atlas
    d = P - c; l = np.linalg.norm(d, axis=1, keepdims=True); R = r
    Q = c + d * np.where(l < R, FACE_TEXELS, 1 + (FACE_TEXELS - 1) * R / np.maximum(l, R))
    tri = Q[F]; area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2; loose = np.zeros(len(F), bool)
    for _ in range(4):
        _, v, G, uv = pack(Q, F, loose, ALBEDO * (.6 / area) ** .5, False); bad = overlaps(G, uv)
        if not bad.any(): break
        loose |= bad
    best = (0,)                          # the packer is greedy, so try a few scales and keep the densest near-square atlas
    for fill in (.5, .6, .7, .8):
        for brute in (False, True):
            tpu = ALBEDO * (fill / area) ** .5; o = pack(Q, F, loose, tpu, brute); w, h = o[0].width, o[0].height
            s = tpu / (w * h) ** .5 * min(1, min(w, h) / max(w, h) / .85)
            if s > best[0]: best = (s, o)
    a, v, G, uv = best[1]; return v, G, uv, a.chart_count


def oct_encode(n, m):
    n = n / np.abs(n).sum(1, keepdims=True); s = np.where(n[:, :2] >= 0, 1, -1)
    return np.rint((np.where(n[:, 2:] < 0, (1 - np.abs(n[:, 1::-1])) * s, n[:, :2]) * .5 + .5) * m).astype(np.uint16)


def oct_decode(q, m):
    e = q / m * 2 - 1; z = 1 - np.abs(e).sum(1); t = np.maximum(-z, 0)[:, None]
    return unit(np.c_[e - np.where(e >= 0, 1, -1) * t, z])


def tangents(P, N, UV, F):              # must match vertexTangents() in viewer_template.html
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]; d1, d2 = UV[F[:, 1]] - UV[F[:, 0]], UV[F[:, 2]] - UV[F[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; w = np.zeros(len(P))
    for k in range(3): np.add.at(w, F[:, k], det)
    w = np.where(w < 0, -1.0, 1.0)          # xatlas mirrors some charts when it rotates them; constant within a chart
    t = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * w[F[:, :1]]; T = np.zeros_like(P)
    for k in range(3): np.add.at(T, F[:, k], t)
    T = T - N * (T * N).sum(1, keepdims=True); bad = np.linalg.norm(T, axis=1) < 1e-12
    T[bad] = np.cross(N[bad], [[0, 1, .01]])
    return unit(T), w


def separate(P, F):
    """Decimation can put distinct vertices on one spot, which a position weld would fuse: move those a few 1/65535 steps apart."""
    P = P.astype(float).copy(); rng = np.random.default_rng(0)
    for _ in range(60):
        q = (np.ptp(P, axis=0).max()) / 65535; Q = np.rint((P - P.min(0)) / q).astype(np.int64); _, w, c = np.unique(Q, axis=0, return_inverse=True, return_counts=True); d = c[w.reshape(-1)] > 1
        tri = Q[F]; flat = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) == 0).all(1); d[F[flat].ravel()] = True
        if not d.any(): break
        P[d] += rng.normal(size=(d.sum(), 3)) * q * 2.5
    return P.astype(np.float32)


def audit(Q, F):
    """Topology of the quantised mesh, welded on exact integer positions."""
    U, w = np.unique(Q, axis=0, return_inverse=True); W = w.reshape(-1)[F]
    E = np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]])
    _, c = np.unique(np.sort(E, 1), axis=0, return_counts=True); _, dc = np.unique(E, axis=0, return_counts=True)
    _, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (len(U),) * 2), directed=False)
    comps = np.sort(np.bincount(lab[W[:, 0]]))[::-1]
    return dict(verts=len(U), boundary=int((c == 1).sum()), nonmanifold=int((c > 2).sum()), flipped=int((dc > 1).sum()),
                degenerate=int(((W[:, 0] == W[:, 1]) | (W[:, 1] == W[:, 2]) | (W[:, 0] == W[:, 2])).sum()), comp_faces=comps[comps > 0].tolist())


def order(F):
    """Breadth-first face order + first-use vertex order: small deltas, so gzip has something to bite on."""
    n = F.max() + 1; at = [[] for _ in range(n)]
    for f, t in enumerate(F.tolist()):
        for v in t: at[v].append(f)
    done = np.zeros(len(F), bool); out = []
    for s in range(len(F)):
        if done[s]: continue
        done[s] = True; st = [s]
        while st:
            f = st.pop(); out.append(f)
            for v in F[f]:
                for g in at[v]:
                    if not done[g]: done[g] = True; st.append(g)
    F = F[out]; _, first = np.unique(F, return_index=True); vo = F.reshape(-1)[np.sort(first)]
    re = np.empty(n, np.int64); re[vo] = np.arange(len(vo)); return vo, re[F]


def encode(Q, UQ, O, F, head):
    """u16 streams (delta + zigzag for attributes, high-watermark for indices), split into low/high byte planes, gzipped."""
    s = []
    for col in np.c_[Q, UQ, O].astype(np.int64).T:
        d = (np.diff(col, prepend=0) + 32768) % 65536 - 32768; s.append(((d << 1) ^ (d >> 63)) & 0xffff)
    f = F.reshape(-1); top = np.maximum.accumulate(np.r_[-1, f])[:-1] + 1; s.append(top - f)
    a = np.concatenate(s).astype(np.uint16)
    return gzip.compress(head + (a & 255).astype(np.uint8).tobytes() + (a >> 8).astype(np.uint8).tobytes(), 9, mtime=0)


def raster(UV, F, size, grow=0.0):
    """Face id and barycentrics per texel. With grow > 0, texels up to that far outside a chart get the closest point of the
    nearest triangle, so gutters and slivers thinner than a texel still receive colour from their own surface."""
    fid = np.full((size, size), -1, np.int32); bc = np.zeros((size, size, 3), np.float32); D = np.full((size, size), np.inf); T = UV[F] * size - .5
    for f, t in enumerate(T):
        lo = np.maximum(np.floor(t.min(0) - grow).astype(int), 0); hi = np.minimum(np.ceil(t.max(0) + grow).astype(int), size - 1) + 1
        if (hi <= lo).any(): continue
        p = np.stack(np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1])), -1).astype(float); a, b, c = t
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]); q = p - a; w = np.zeros(p.shape[:2] + (3,)); dist = np.full(p.shape[:2], np.inf)
        if abs(d) > 1e-9:
            w[..., 1] = (q[..., 0] * (c[1] - a[1]) - (c[0] - a[0]) * q[..., 1]) / d; w[..., 2] = ((b[0] - a[0]) * q[..., 1] - q[..., 0] * (b[1] - a[1])) / d
            w[..., 0] = 1 - w[..., 1] - w[..., 2]; dist[(w >= -1e-4).all(-1)] = 0
        if grow:
            for k in range(3):
                e0, e1 = t[k], t[(k + 1) % 3]; e = e1 - e0; s = np.clip(((p - e0) @ e) / max(e @ e, 1e-12), 0, 1); r = np.linalg.norm(p - e0 - s[..., None] * e, axis=-1); m = r < dist
                w[m] = 0; w[m, k] = 1 - s[m]; w[m, (k + 1) % 3] = s[m]; dist[m] = r[m]
        win = np.s_[lo[1]:hi[1], lo[0]:hi[0]]; m = (dist < D[win]) & (dist <= grow); D[win][m] = dist[m]; fid[win][m] = f; bc[win][m] = w[m]
    return fid, bc


def shrink(img, mask, k):
    """Box-downsample covered texels only, then fill the gutters so mip-mapping never pulls in background."""
    h = img.shape[0] // k; b = lambda a: a.reshape(h, k, h, k, -1).mean((1, 3))
    m = b(mask.astype(np.float32)); return GLB.dilate(b(img * mask[..., None]) / np.maximum(m, 1e-6), m[..., 0] > 0)


def main(cid):
    char = next(c for c in json.loads((HERE / "characters.json").read_text()) if c["id"] == cid)
    src = HERE.parent / "models" / char["file"]; g = GLB(src); lo = dict(np.load(CACHE / f"{cid}.lo.npz")); lo["P"] = separate(lo["P"], lo["F"])
    v, F, UV, charts = unwrap(lo["P"], lo["F"], char["face"]); P = lo["P"][v].astype(float)
    vo, F = order(F); P, UV, v = P[vo], UV[vo], v[vo]

    # high-poly reference as a cloud of texels
    size = min(2048, max(g.image(q).shape[0] for q in g.slot)); hi = GLB.raster(g, size); m = hi["mask"]; hp, hn, htan, hfid = hi["pos"][m], hi["nrm"][m], hi["tan"][m], hi["fid"][m]
    # parts painted from a shared flat swatch cover almost no texels: sample their surface instead, coloured by their UVs
    T3, U2 = g.P[g.F].astype(float), g.UV[g.F].astype(float) * size; ar = np.linalg.norm(np.cross(T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0]), axis=1) / 2
    e1, e2 = U2[:, 1] - U2[:, 0], U2[:, 2] - U2[:, 0]; ua = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2; per = np.median(ar[ua > .5] / ua[ua > .5]); thin = np.nonzero((ua < .05 * ar / per) & (ar > 0))[0]
    rng = np.random.default_rng(0); ef = np.repeat(thin, np.ceil(ar[thin] / per).astype(int)) if len(thin) else thin; b = np.sort(rng.random((len(ef), 2)), 1); b = np.c_[b[:, 0], b[:, 1] - b[:, 0], 1 - b[:, 1]][..., None]
    mix = lambda A: (A[g.F[ef]] * b).sum(1).astype(np.float32); euv = np.clip((g.UV[g.F[ef]] * b).sum(1) * size, 0, size - 1).astype(int)
    hp, hn, htan, hfid = np.vstack([hp, mix(g.P)]), np.vstack([hn, unit(mix(g.N))]).astype(np.float32), np.vstack([htan, mix(g.T[:, :3])]), np.r_[hfid, ef]; print("surface samples for swatch parts:", len(ef), "on", len(thin), "faces")
    tree = cKDTree(hp)

    # smooth normals from the source, unless they disagree with the decimated shape
    LF = lo["F"]; tri = lo["P"][LF].astype(float); fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); gn = np.zeros((len(lo["P"]), 3))
    for k in range(3): np.add.at(gn, LF[:, k], fn)
    gn = unit(gn); _, i = tree.query(lo["P"], 48, workers=2); w = np.maximum((hn[i] * gn[:, None]).sum(-1), 0) ** 2
    sn = unit((hn[i] * w[..., None]).sum(1)); sn = np.where((sn * gn).sum(1, keepdims=True) > .6, unit(sn + .35 * gn), gn)

    srcq = audit(g.P, g.F)
    for bits in (13, 14, 15, 16):
        M = 2 ** bits - 1; lo3, hi3 = P.min(0), P.max(0); ext = float((hi3 - lo3).max())
        Q = np.rint((P - lo3) / ext * M).astype(np.int64); report = audit(Q, F)
        fail = [k for k in ("boundary", "nonmanifold", "flipped", "degenerate") if report[k]]
        if report["verts"] != len(lo["P"]): fail.append("merged vertices")
        if len(report["comp_faces"]) != len(srcq["comp_faces"]): fail.append("components")
        if min(report["comp_faces"]) < 200: fail.append("shards")
        if not fail: break
    P = lo3 + Q / M * ext; UM = 2 ** 14 - 1; UQ = np.rint(np.clip(UV, 0, 1) * UM).astype(np.int64); UV = UQ / UM
    OM = 1023; O = oct_encode(sn[v], OM); N = oct_decode(O.astype(float), OM); T, W = tangents(P, N, UV, F)

    tri = P[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    rng = np.random.default_rng(0); A = np.linalg.norm(fn, axis=1); f = np.r_[np.arange(len(F)), rng.choice(len(F), 400000, p=A / A.sum())]
    sp = np.einsum("fk,fkd->fd", rng.dirichlet([1, 1, 1], len(f)), tri[f])
    dev = cKDTree(sp).query(g.U, workers=2)[0]; back = tree.query(sp, workers=2)[0]
    report.update(tris=len(F), gpu_verts=len(P), bits=bits, charts=charts, uv_overlaps=int(overlaps(F, UV).sum()), min_y=round(float(P[:, 1].min()), 5), volume=round(float((tri[:, 0] * np.cross(tri[:, 1], tri[:, 2])).sum() / 6), 5),
                  max_dev_mm=round(1000 * float(max(dev.max(), back.max())), 2), max_dev_at=[round(float(x), 2) for x in g.U[dev.argmax()]], p99_dev_mm=round(1000 * float(np.quantile(dev, .99)), 2))
    if report["uv_overlaps"] > 5: fail.append("overlapping UVs")
    if abs(report["min_y"]) > .002: fail.append("feet")
    if report["max_dev_mm"] > 12: fail.append("shape deviation")

    # bake
    fid, bc = raster(UV, F, BAKE, 3.0); k = fid >= 0; fk, bk = F[fid[k]], bc[k][..., None]
    p, n, t = ((x[fk] * bk).sum(1).astype(np.float32) for x in (P, N, T)); n = unit(n)
    agree = lambda i, n: np.maximum((hn[i] * n[:, None]).sum(-1), 0)          # ignore the far side of thin parts
    d, i = tree.query(p, 10, workers=2); a = agree(i, n)
    bad = np.nonzero(a.max(1) < .3)[0]
    if len(bad):
        d2, i2 = tree.query(p[bad], 160, workers=2); a2 = agree(i2, n[bad]); o = np.argsort(np.where(a2 > .3, d2, d2 + 1), 1)[:, :10]
        d[bad], i[bad], a[bad] = (np.take_along_axis(x, o, 1) for x in (d2, i2, a2)); a[a.max(1) < .3] = 1
    sig = np.median(tree.query(hp[::997], 2)[0][:, 1]) * .75
    w = a ** 3 * (a > .5 * a.max(1, keepdims=True)); d0 = np.where(w > 0, d, 9).min(1, keepdims=True); w = w * np.exp(-(d ** 2 - d0 ** 2) / (2 * sig ** 2)); w = (w / np.maximum(w.sum(1, keepdims=True), 1e-20)).astype(np.float32)

    def gather(x): return (x[i] * w[..., None]).sum(1)

    def texels(q):                       # maps come at different resolutions
        x = g.image(q); x = x if x.shape[0] == size else np.asarray(Image.fromarray(x).resize((size, size), Image.Resampling.BOX if x.shape[0] > size else Image.Resampling.BILINEAR)); return np.vstack([x[m], x[euv[:, 1], euv[:, 0]]]).astype(np.float32)

    def put(x): o = np.zeros((BAKE, BAKE, 3), np.float32); o[k] = x; return o
    save = lambda name, x: Image.fromarray(np.clip(np.rint(x), 0, 255).astype(np.uint8)).save(CACHE / f"{cid}.{name}.png")
    save("albedo", shrink(put(gather(texels("albedo"))), k, BAKE // ALBEDO))
    for q in ("orm", "emissive"): save(q, shrink(put(gather(texels(q))), k, BAKE // AUX))
    ht = unit(htan - hn * (htan * hn).sum(1, keepdims=True)); hb = np.cross(hn, ht) * g.T[g.F[hfid, 0], 3:4]
    x = texels("normal") / 127.5 - 1; on = gather(unit(ht * x[:, :1] + hb * x[:, 1:2] + hn * x[:, 2:]).astype(np.float32))
    t = unit(t - n * (t * n).sum(1, keepdims=True)); bt = np.cross(n, t) * W[fk[:, 0], None]; ts = np.stack([(on * t).sum(1), (on * bt).sum(1), np.maximum((on * n).sum(1), .05)], -1)
    x = shrink(put(unit(ts)), k, BAKE // AUX); save("normal", unit(x) * 127.5 + 127.5)

    mesh = encode(Q, UQ, O, F, struct.pack("<4I4f", len(P), F.size, M, OM, *lo3, ext)); (CACHE / f"{cid}.mesh.gz").write_bytes(mesh)
    st = g.j["materials"][0].get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)
    info = dict(id=cid, src_tris=len(g.F), src_bytes=src.stat().st_size, tex=int(g.image("albedo").shape[0]), emissive_strength=round(st, 3), emissive_max=int(g.image("emissive").max()), mesh_kb=round(len(mesh) / 1024, 1), audit=report, fail=fail)
    (CACHE / f"{cid}.json").write_text(json.dumps(info)); print("FAIL" if fail else "ok  ", json.dumps(info)); sys.exit(bool(fail))


main(sys.argv[1])
