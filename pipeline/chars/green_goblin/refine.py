#!/usr/bin/env python3
"""In-place repaint of models/green_goblin.glb: every sculpted part is segmented, then painted with its own material.
Hard parts (glider, blades, buckles, frames) are planed flat with crisp edges; topology and UVs are untouched.   python3 pipeline/chars/green_goblin/refine.py [--res 4096] [in.glb out.glb]
Default input is the committed GLB (git show bb14404:models/green_goblin.glb).

Segmentation: strokes drawn on orthographic views (STROKES below, mm) seed a watershed over the faces in which concave
creases are walls, so colour borders sit on the sculpted borders.  '!' strokes are exact shapes (straight wing panels)."""
import argparse, ctypes, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "pipeline"))
from glbio import GLB, unit

BASE = "bb14404:models/green_goblin.glb"
LAB = "green hood tan pouch brown bronze steel silver gold purple mesh guard wrap metal skin lens rim glow bomb scale".split()
ID = {k: i for i, k in enumerate(LAB)}
COVER = {(27., -5.): "skin rim lens hood", (340., 30.): "green scale bronze silver mesh purple brown guard steel", (20., 30.): "green scale bronze silver mesh purple brown guard steel", (30., 0.): "green tan brown steel guard", (0., 0.): "silver gold green mesh guard brown tan steel", (330., 0.): "green mesh guard rim silver gold", (60., 0.): "hood brown green bronze gold tan steel", (90., 0.): "guard green silver purple bronze brown gold", (75., 0.): "rim skin", (315., 0.): "hood green", (180., 0.): "green tan"}   # what exact shapes may replace, per view
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


# ---------------------------------------------------------------- views, rasteriser
def basis(az, el):
    A, E = np.radians(az), np.radians(el); r = np.array([np.cos(A), 0, -np.sin(A)])
    f = np.array([np.sin(A) * np.cos(E), np.sin(E), np.cos(A) * np.cos(E)]); return r, np.cross(f, r), f


class View:
    """Orthographic z-buffer of the whole model."""
    C = np.array([0, .45, .05])

    def __init__(s, P, F, az, el, ppm):
        s.r, s.u, s.f = basis(az, el); s.s = ppm; s.W = s.H = int(1.0 * ppm)
        q = P - s.C; V = np.stack([q @ s.r * ppm + s.W / 2 - .5, -(q @ s.u) * ppm + s.H / 2 - .5, q @ s.f], 1)
        s.id, s.z = zbuffer(V, F, s.W, s.H)

    def px(s, p):
        q = p - s.C.astype(p.dtype); return q @ s.r.astype(p.dtype) * s.s + s.W / 2 - .5, -(q @ s.u.astype(p.dtype)) * s.s + s.H / 2 - .5, q @ s.f.astype(p.dtype)

    def depth(s, p):
        x, y, z = s.px(p); return s.z[y.round().astype(int).clip(0, s.H - 1), x.round().astype(int).clip(0, s.W - 1)] - z


def zbuffer(V, F, w, h):
    """Vectorised triangle splatting: every triangle is covered by a barycentric lattice finer than a pixel."""
    T = V[F]; e = np.maximum(np.abs(T[:, 1] - T[:, 0])[:, :2].max(1), np.maximum(np.abs(T[:, 2] - T[:, 0])[:, :2].max(1), np.abs(T[:, 2] - T[:, 1])[:, :2].max(1)))
    n = np.maximum(np.ceil(e * 1.5).astype(int), 1); z = np.full(w * h, -9e9, np.float64); ids = np.full(w * h, -1, np.int64)
    for k in np.unique(n):
        f = np.nonzero(n == k)[0]; i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij"); m = i + j <= k
        a, b = i[m] / k, j[m] / k; B = np.stack([1 - a - b, a, b], 1)
        for c in np.array_split(f, max(1, len(f) * len(B) // 4_000_000)):
            p = np.einsum("lk,fkc->flc", B, T[c]).reshape(-1, 3); x, y = p[:, 0].round().astype(int), p[:, 1].round().astype(int); q = (x >= 0) & (y >= 0) & (x < w) & (y < h)
            t = (y * w + x)[q]; zz = p[q, 2]; ff = np.repeat(c, len(B))[q]; o = np.argsort(zz); t, zz, ff = t[o], zz[o], ff[o]
            win = zz > z[t]; t, zz, ff = t[win], zz[win], ff[win]; z[t] = zz; ids[t] = ff      # ascending order: the last write is the nearest
    return ids.reshape(h, w), z.reshape(h, w)


def strokes():
    v = None
    for ln in STROKES.split("\n"):
        t = ln.split("#")[0].split()
        if not t: continue
        if t[0][0] == "@": v = tuple(map(float, t[0][1:].split(",")))[:2]; continue
        yield v, t[0], float(t[1]), np.array([list(map(float, q.split(","))) for q in t[2:]]) / 1000


class Seg:
    def __init__(s, g):
        s.g = g; s.U = g.U.astype(float); s.W = W = g.weld[g.F]; s.P = g.P.astype(float); s.views = {}
        e = np.sort(np.vstack([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), 1); f = np.tile(np.arange(len(W)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, f = e[o], f[o]
        s.e, s.a, s.b = e[::2], f[::2], f[1::2]; t = s.U[W]; s.fn = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])); s.fc = t.mean(1); s.area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        d = s.fc[s.b] - s.fc[s.a]; s.l = np.linalg.norm(d, axis=1) + 1e-9; s.ang = np.arccos(np.clip((s.fn[s.a] * s.fn[s.b]).sum(1), -1, 1)); s.conc = (d * s.fn[s.a]).sum(1) > 0

    def plane(s):
        """Machine the hard parts: bilateral filtering of the face normals makes facets flat and edges straight; then folded slivers are relaxed."""
        g, n = s.g, len(s.U); y = s.fc[:, 1]; has = lambda q: np.isin(s.lab, [ID[k] for k in q.split()]); s.hard = has("bronze steel silver metal") | (has("mesh") & (y < .33))
        hard = s.hard & ((has("metal mesh steel bronze") & (y < .262)) | (has("metal") & (y < .34)) | (has("silver") & (s.fc[:, 0] > .1) & (y > .594)))      # glider and forearm blades
        ok = hard[s.a] & hard[s.b]; a, b = np.r_[s.a[ok], s.b[ok]], np.r_[s.b[ok], s.a[ok]]; N = s.fn.copy(); m = len(N); ar = s.area + 1e-12; U0 = s.U.copy()
        for _ in range(30):
            w = ar[b] * np.exp(-((N[a] - N[b]) ** 2).sum(1) / (2 * .32 ** 2)); q = ar[:, None] * N
            for k in range(3): q[:, k] += np.bincount(a, w * N[b, k], m)
            N[hard] = unit(q)[hard]
        free = np.ones(n, bool); free[np.unique(s.W[~hard])] = False; u = s.U; free[(u[:, 1] < .2) & (u[:, 0] > -.012) & (u[:, 0] < .09) & (u[:, 2] > -.01) & (u[:, 2] < .2)] = False; f = np.nonzero(hard)[0]; W = s.W[f]; cnt = np.maximum(np.bincount(W.ravel(), np.repeat(ar[f], 3), n), 1e-12); P = s.U.copy()
        vn = unit(np.stack([np.bincount(s.W.ravel(), np.repeat(s.fn[:, k] * ar, 3), n) for k in range(3)], 1)); d, i = cKDTree(s.fc).query(s.U, k=120, workers=2)      # thin plates: never push one side through the other
        opp = ((s.fn[i] * vn[:, None]).sum(2) < -.2) & (np.abs(((s.fc[i] - s.U[:, None]) * vn[:, None]).sum(2)) > 1e-5); th = np.where(opp, d, 9).min(1); cap = np.where(th < .004, 0, np.minimum(.0016, .25 * th))[:, None]
        for _ in range(25):
            c = P[W].mean(1); d = np.zeros((n, 3))
            for k in range(3):
                h = ((c - P[W[:, k]]) * N[f]).sum(1) * ar[f]
                for j in range(3): d[:, j] += np.bincount(W[:, k], h * N[f, j], n)
            P[free] += (d / cnt[:, None])[free]; e = P - U0; l = np.linalg.norm(e, axis=1, keepdims=True); P = U0 + e * np.minimum(1, cap / np.maximum(l, 1e-12))
        for _ in range(20):                                                    # put back anything that turned over
            bad = (unit(np.cross(P[s.W[:, 1]] - P[s.W[:, 0]], P[s.W[:, 2]] - P[s.W[:, 0]])) * s.fn).sum(1) < .2; v = np.unique(s.W[bad]); v = v[np.abs(P[v] - U0[v]).sum(1) > 0]
            if not len(v): break
            P[v] = U0[v]
        g.set_positions(P); print("planed", int(hard.sum()), "faces; folded %d -> %d, max %.2f mm, %d vertices, area %.1f -> %.1f mm2" % g.unfold(), flush=True); g.P[:, 1] = np.maximum(g.P[:, 1], 0)
        L, H = s.lab, s.hard; g.U = np.zeros((n, 3), np.float32); g.U[g.weld] = g.P; Seg.__init__(s, g); s.lab, s.hard = L, H

    def flats(s):
        """Bilateral-smoothed facet normals on the samples of the hard parts (baked into the normal map, so machined edges stay razor sharp)."""
        k = np.nonzero(s.hard[s.sf])[0]; s.hk = k; N = s.fn[s.sf[k]].astype(np.float32); s.ht = cKDTree(np.hstack([s.sp[k], s.fn[s.sf[k]] * .0012])); d, i = s.ht.query(np.hstack([s.sp[k], N * .0012]), k=16, workers=2); K = np.exp(-(d / .0016) ** 2).astype(np.float32)
        for _ in range(6):
            q = np.zeros_like(N)
            for j in range(16): q += (K[:, j] * np.exp(-((N - N[i[:, j]]) ** 2).sum(1) / (2 * .28 ** 2)))[:, None] * N[i[:, j]]
            N = unit(q).astype(np.float32)
        s.hn = N

    def view(s, v, ppm=2400):
        if v not in s.views: s.views[v] = View(s.P, s.g.F, *v, ppm)
        return s.views[v]

    def label(s):
        """Seeded watershed: crossing a crease costs its turning angle."""
        lab = np.full(len(s.W), -1)
        for v, l, w, q in strokes():
            if l[0] == "!": continue
            V = s.view(v); x = (q[:, 0] - V.C @ V.r) * V.s + V.W / 2 - .5; y = -(q[:, 1] - V.C @ V.u) * V.s + V.H / 2 - .5
            im = Image.new("L", (V.W, V.H)); d = ImageDraw.Draw(im); pts = list(zip(x, y))
            d.polygon(pts, fill=1) if w == 0 else d.line(pts, fill=1, width=max(int(w * V.s / 1000), 1), joint="curve")
            im = np.asarray(im) > 0; k = np.unique(V.id[im]); k = k[k >= 0]
            if w == 0: cx, cy, _ = V.px(s.fc[k]); k = k[im[cy.astype(int).clip(0, V.H - 1), cx.astype(int).clip(0, V.W - 1)]]
            lab[k[s.fn[k] @ V.f > .15]] = ID[l]
        w = .05 * s.l + .02 * np.maximum(s.ang - s.l / .02, 0) * s.conc + .003 * np.maximum(s.ang - s.l / .01, 0) * ~s.conc + 1e-9
        n = len(lab); G = coo_matrix((np.r_[w, w], (np.r_[s.a, s.b], np.r_[s.b, s.a])), (n, n)).tocsr()
        src = dijkstra(G, indices=np.nonzero(lab >= 0)[0], min_only=True, return_predecessors=True)[2]; s.seeds = lab; s.lab = lab[src]; return s.lab

    def samples(s, step=.001):
        """Uniform surface samples carrying smoothed labels, ambient occlusion and curvature."""
        rng = np.random.default_rng(1); n = np.maximum(np.ceil(s.area / step ** 2).astype(int), 1); f = np.repeat(np.arange(len(n)), n)
        r1, r2 = np.sqrt(rng.random(len(f))), rng.random(len(f)); B = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)[..., None]
        s.sf = f; s.sp = (s.U[s.W[f]] * B).sum(1); s.sn = unit((s.g.N[s.g.F[f]] * B).sum(1)); X = np.hstack([s.sp, s.sn * .0025]); s.tree = cKDTree(X); print("samples", len(f), flush=True)
        d, i = s.tree.query(X, k=14, workers=2); L = np.zeros((len(f), len(LAB)), np.float32); L[np.arange(len(f)), s.lab[f]] = 1; K = np.exp(-(d / .0012) ** 2).astype(np.float32)
        for _ in range(8):
            acc = np.zeros_like(L); ks = K.sum(1)
            for k in range(14): acc += K[:, k:k + 1] * L[i[:, k]]
            L = acc / ks[:, None]
        s.L = L
        occ = np.zeros(len(f), np.float32); occ2 = np.zeros(len(f), np.float32); tot = np.zeros(len(f), np.float32); N = 90; ga = np.pi * (3 - 5 ** .5)
        for k in range(N):                                                     # visibility from a Fibonacci sphere of directions
            y = 1 - 2 * (k + .5) / N; V = View(s.P, s.g.F, np.degrees(k * ga) % 360, np.degrees(np.arcsin(y)), 700); c = np.clip(s.sn @ V.f, 0, 1); d = V.depth(s.sp + s.sn * .0015)
            tot += c; occ += c * (d < .003); occ2 += c * np.clip(1 - (d - .001) / .012, 0, 1)
        s.ao = np.stack([occ / tot, occ2 / tot], 1)                            # wide, tight (12 mm)
        ao = np.zeros_like(s.ao); ks = K.sum(1)
        for k in range(14): ao += K[:, k:k + 1] * s.ao[i[:, k]]
        s.ao = ao / ks[:, None]
        s.creases()

    def creases(s):
        """Points along sharp concave / convex edges, with strength; used for crisp recess lines and worn edges."""
        A, B = s.U[s.e[:, 0]], s.U[s.e[:, 1]]; L = np.linalg.norm(B - A, axis=1); x = np.maximum(s.ang - s.l / .012, 0); out = []
        for sel, lo, hi in ((s.conc & (x > .035), .018, .12), (~s.conc & (x > .22), .015, .40)):
            k = np.nonzero(sel)[0]; n = len(s.U); L_ = L * (x > hi); q = ss(.05, .5, x)
            for _ in range(4):                                                 # carry the strength along the line so it never breaks into dashes
                num = np.zeros(n); den = np.zeros(n) + 1e-9
                for j in (0, 1): np.add.at(num, s.e[k, j], q[k] * L[k]); np.add.at(den, s.e[k, j], L[k])
                q[k] = np.maximum(q[k], .97 * (num / den)[s.e[k]].mean(1))
            c = connected_components(coo_matrix((np.ones(len(k)), (s.e[k, 0], s.e[k, 1])), (n, n)), False)[1]
            k = k[np.bincount(c[s.e[k, 0]], L_[k], n)[c[s.e[k, 0]]] > lo]                  # only lines that lead somewhere, no stray dashes
            n = np.maximum(np.ceil(L[k] / .0004).astype(int), 1); i = np.repeat(k, n); t = np.concatenate([(np.arange(m) + .5) / m for m in n])[:, None]
            out.append((cKDTree(A[i] * (1 - t) + B[i] * t), q[i].astype(np.float32)))
        s.cre = out


# ---------------------------------------------------------------- noise and patterns (object space, metres)
def noise(p, scale, seed=0):
    q = p / scale + 1000; i = np.floor(q).astype(np.int64); f = (q - i).astype(np.float32); f = f * f * (3 - 2 * f); o = np.zeros(len(p), np.float32)
    for c in range(8):
        d = np.array([c & 1, c >> 1 & 1, c >> 2]); j = i + d; h = (j[:, 0] * 73856093 ^ j[:, 1] * 19349663 ^ j[:, 2] * 83492791 ^ seed * 2654435761) & 0xffffffff; h = (h ^ h >> 15) * 2246822519 & 0xffffffff; h = (h ^ h >> 13) & 0xffff
        o += h.astype(np.float32) / 65535 * np.where(d, f, 1 - f).prod(1).astype(np.float32)
    return o


fbm = lambda p, scale, seed=0, n=3: sum(noise(p, scale / 2 ** k, seed + k) * .5 ** k for k in range(n)) / sum(.5 ** k for k in range(n))


def tri(p, n):
    """Dominant-plane 2D coordinates."""
    a = np.abs(n).argmax(1); return np.where(a == 0, p[:, 2], p[:, 0]), np.where(a == 1, p[:, 2], p[:, 1])


def hexcell(u, v, pitch):
    """0 at the cell centre, .5 on the border."""
    u, v = u / pitch, v / pitch; k = 3 ** .5; best = np.full(len(u), 9., np.float32)
    for o in (0, .5):
        a, b = u - o, v / k - o; a, b = np.abs(a - np.round(a)), np.abs(b - np.round(b)) * k; best = np.minimum(best, np.maximum(a, a * .5 + b * k / 2))
    return best


# ---------------------------------------------------------------- painter
class Painter:
    def __init__(s, src, res):
        s.g = GLB(src); s.res = res; s.seg = Seg(s.g); s.seg.label(); s.seg.plane()

    def run(s, out):
        g, R = s.g, s.res; s.seg.samples(); s.seg.flats(); s.exact = {}
        for v, l, w, q in strokes():
            if l[0] == "!": s.exact.setdefault(v, []).append((ID[l[1:].split("<")[0]], w / 1000, q, float((l + "<9e9").split("<")[1]) / 1000))
        s.pre(); m = g.raster(R); mask = m["mask"]; hit = np.zeros(len(g.F), bool); hit[np.unique(m["fid"][mask])] = True
        for f in np.nonzero(~hit)[0]:                                          # sub-texel faces get their centroid texel
            x, y = np.clip((g.UV[g.F[f]].mean(0) * R - .5).round().astype(int), 0, R - 1)
            if not mask[y, x]: mask[y, x] = True; m["pos"][y, x] = g.P[g.F[f]].mean(0); m["nrm"][y, x] = unit(g.N[g.F[f]].mean(0)); m["fid"][y, x] = f
        P, N, T, fid = m["pos"][mask], m["nrm"][mask], m["tan"][mask], m["fid"][mask]; del m
        flat = np.zeros((len(P), 2), np.float32); k = np.nonzero(s.seg.hard[fid])[0]; T = unit(T - N * (T * N).sum(1, keepdims=True))
        for j in np.array_split(k, max(1, len(k) // 700_000)):                 # facet normal in tangent space
            fn = s.seg.fn[fid[j]]; d, i = s.seg.ht.query(np.hstack([P[j], fn * .0012]), k=4, workers=2); w = 1 / (d + 1e-4) ** 2; q = unit((s.seg.hn[i] * w[..., None]).sum(1)); z = np.maximum((q * N[j]).sum(1), .3)
            flat[j] = np.stack([(q * T[j]).sum(1), (q * np.cross(N[j], T[j])).sum(1) * g.T[g.F[fid[j], 0], 3]], 1) / z[:, None]
        del T; n = len(P); print("texels", n, flush=True)
        ch = np.zeros((n, 10), np.float32)
        for i in range(0, n, 700_000): ch[i:i + 700_000] = s.shade(P[i:i + 700_000].astype(np.float64), N[i:i + 700_000].astype(np.float64)); print(".", end="", flush=True)
        def full(c): z = np.zeros((R, R, c.shape[1]), np.float32); z[mask] = c; return g.dilate(z, mask)
        half = lambda a: a.reshape(R // 2, 2, R // 2, 2, -1).mean((1, 3)) if R > 2048 else a
        g.set_image("albedo", full(ch[:, :3]).clip(0, 255).round()); g.set_image("orm", half(full(ch[:, 3:6] * 255)).clip(0, 255).round()); g.set_image("emissive", half(full(ch[:, 7:10])).clip(0, 255).round())
        uv = g.UV[g.F]; e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; au = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2; tx = np.sqrt(s.seg.area.sum() / au.sum()) / R; print("texel mm", tx * 1000)
        H = gaussian_filter(full(ch[:, 6:7])[..., 0], .6 * R / 2048) / tx; gy, gx = np.gradient(H); fl = full(flat); nn = unit(np.stack([fl[..., 0] - gx, fl[..., 1] + gy, np.ones_like(gx)], -1)); g.set_image("normal", ((unit(half(nn)) * .5 + .5) * 255).round())
        g.save(out)

    # -------- shapes that need set-up
    def pre(s):
        pass

    def weights(s, p, n):
        S = s.seg; d, i = S.tree.query(np.hstack([p, n * .0025]), k=4, workers=2); w = 1 / (d + 1e-4) ** 2; w = (w / w.sum(1, keepdims=True)).astype(np.float32)
        L = sum(w[:, k:k + 1] * S.L[i[:, k]] for k in range(4)); ao = sum(w[:, k:k + 1] * S.ao[i[:, k]] for k in range(4))
        o = np.argsort(L, 1)[:, -2:]; r = np.arange(len(p)); a, b = o[:, 1], o[:, 0]; t = ss(0, .22, L[r, a] - L[r, b]) * .5 + .5; W = np.zeros_like(L); W[r, a] = t; W[r, b] = 1 - t
        edge = L[r, a] - L[r, b]                                               # 0 on a colour border, 1 inside
        for v, items in s.exact.items():
            V = S.view(v); fc = n @ V.f; seen = V.depth(p) < .003; vis = fc > .12; k = np.nonzero(vis)[0]; q = np.stack([p[k] @ V.r, p[k] @ V.u], 1)
            for l, w_, poly, far in items:
                lo, hi = poly.min(0) - w_ - .001, poly.max(0) + w_ + .001; j = np.nonzero(((q > lo) & (q < hi)).all(1))[0]
                if not len(j): continue
                ok = (np.isin(np.argmax(W[k[j]], 1), [ID[x] for x in COVER.get(v, "metal steel bronze mesh").split()]) & ((l != ID["mesh"]) | (p[k[j], 1] > .335) | (fc[k[j]] > .5)) & (seen[k[j]] if far > 1 else np.abs(p[k[j]] @ V.f - far + .03) < .03)) if l != ID["glow"] else seen[k[j]] & (fc[k[j]] > .5)
                if l == ID["skin"] and v != (27., -5.): r_, u_, f_ = basis(27, -5); a_, b_ = p[k[j]] @ r_ * 1000, p[k[j]] @ u_ * 1000; ok &= np.minimum(np.hypot(a_ + 82.7, b_ - 835.4), np.hypot(a_ + 48.1, b_ - 839)) + 99 * ((p[k[j]] - View.C) @ f_ < np.where(a_ < -65, -.024, -.011)) > 15.2      # goggle cups stay black
                j = j[ok]
                if not len(j): continue
                sd = (w_ / 2 - pdist(q[j], poly)) if w_ else np.where(inside(q[j], poly), 1, -1) * pdist(q[j], np.vstack([poly, poly[:1]]))
                m = ss(-.0003, .0003, sd).astype(np.float32); kk = k[j]; new = W[kk].argmax(1) != l; W[kk] *= 1 - m[:, None]; W[kk, l] += m; near = np.abs(sd) < .0012; e = np.where(near & (l != ID["hood"]), np.abs(sd) / .0012, np.where(sd > 0, 1, edge[kk])); edge[kk] = np.where(new | (l == ID["hood"]), e, edge[kk])
        return W, ao, edge

    def shade(s, p, n):
        W, ao, edge = s.weights(p, n); S = s.seg; N = len(p); wide, tight = ao[:, 0], ao[:, 1]
        cr = []
        for tr, st in S.cre:
            d, i = tr.query(p, distance_upper_bound=.004, workers=2); h = np.isfinite(d); q = np.where(h, st[np.where(h, i, 0)], 0); cr.append((np.where(h, d, 1).astype(np.float32), q))
        (dc, sc), (dx, sx) = cr; groove = ss(.0007, .0001, dc) * sc; soft = ss(.0030, 0, dc) * sc; wear = ss(.0008, .0001, dx) * sx
        big, mid, fine = fbm(p, .05, 1), fbm(p, .012, 5), fbm(p, .0025, 9)
        chip = np.full(N, 9.)                                                  # signed distance to the torn panels (< 0 inside)
        for v, q in TEARS:
            V = S.view(v); q = np.array(q) / 1000.; x = np.stack([p @ V.r, p @ V.u], 1); j = np.nonzero(((x > q.min(0) - .003) & (x < q.max(0) + .003)).all(1) & (n @ V.f > .1))[0]; j = j[V.depth(p[j]) < .004] if len(j) else j
            if len(j): chip[j] = np.where(inside(x[j], q), -1, 1) * pdist(x[j], np.vstack([q, q[:1]]))
        A = np.zeros((N, 3), np.float32); ro = np.zeros(N, np.float32); me = np.zeros(N, np.float32); h = np.zeros(N, np.float32); em = np.zeros((N, 3), np.float32)
        ctx = dict(p=p, n=n, wide=wide, tight=tight, groove=groove, soft=soft, wear=wear, big=big, mid=mid, fine=fine, edge=edge, W=W, dc=dc, dx=dx, chip=chip)
        for k, name in enumerate(LAB):
            j = np.nonzero(W[:, k] > .004)[0]
            if not len(j): continue
            c = {q: x[j] for q, x in ctx.items()}; a, r, m, hh, e = getattr(s, "m_" + name)(c); w = W[j, k]
            A[j] += w[:, None] * a; ro[j] += w * r; me[j] += w * m; h[j] += w * hh; em[j] += w[:, None] * e
        occ = np.clip(.25 + .85 * np.minimum(wide * 1.25, 1) * ss(-.1, .8, tight + .25), 0, 1)
        return np.hstack([A, occ[:, None], ro.clip(.05, 1)[:, None], me.clip(0, 1)[:, None], h[:, None], em]).astype(np.float32)

    # -------- materials: return albedo, roughness, metalness, height (m), emission
    def base(s, c, col, dark, lite, r, m, wear=.6, grime=.7, var=.16):
        """Painted / bare metal: tonal variation, dark recesses, worn bright edges."""
        v = 1 + var * (c["big"] - .5) * 2 + var * .6 * (c["mid"] - .5) * 2; a = col * v[:, None]
        rec = np.clip(grime * (1 - ss(.35, .85, c["tight"])) + .35 * c["soft"], 0, 1); a = mix(a, rec, dark); a = mix(a, .85 * c["groove"], dark * .5)
        w = wear * c["wear"] * ss(.3, .6, c["mid"] + .25 * c["fine"]); a = mix(a, w, lite)
        return a, r + .18 * rec - .06 * w + .10 * (c["fine"] - .5), np.full(len(v), m, np.float32) * (1 - .4 * rec), -.00015 * c["groove"], 0

    def m_green(s, c):
        x, y = c["p"][:, 0], c["p"][:, 1]; c = dict(c, wear=c["wear"] * np.where(((x > .1) & (y > .5) & (y < .605)) | ((x < -.19) & (y > .55) & (y < .67)), .15, 1))      # gloves are cloth: no bare edges
        t = ss(.35, .72, c["big"]); col = mix(np.tile(rgb("477A1F"), (len(t), 1)), t, rgb("7E9F2E")); a, r, m, h, e = s.base(c, col, rgb("12240F"), rgb("C9DC7A"), .36, .55, .7, .85)
        d = c["chip"]; j = np.nonzero(d < .0022)[0]
        if len(j):                                                             # broken plating: dark lip, then the purple mesh underneath
            q = {k: x[j] for k, x in c.items()}; b, r2, m2, h2, _ = s.m_mesh(q); d = d[j]; b = b * ss(.0002, -.0022, d)[:, None] * .95 + rgb("1A120C") * (1 - ss(.0002, -.0022, d))[:, None]
            w = ss(.0002, -.0001, d); lip = ss(.0014, .0003, d) * (1 - w); a[j] = mix(mix(a[j], .7 * lip, rgb("C4CF86")), w, b); r[j] += w * (r2 - r[j]); m[j] += w * (m2 - m[j]); h[j] += w * (h2 - .0006)
        return a, r, m, h, e

    def m_scale(s, c):
        u, v = c["p"] @ basis(0, 40)[0], c["p"] @ basis(0, 40)[1]; w = .003 * (c["mid"] - .5); d = hexcell(u + w, v - w, .0125); line = ss(.40, .47, d); a, r, m, h, e = s.m_green(c)
        a = mix(a * (1.12 - .5 * d)[:, None], .9 * line, rgb("0E1A0B")); return a, r + .2 * line, m, h - .0005 * line, e

    def m_hood(s, c):
        p = c["p"]; t = ss(.3, .75, c["big"]); col = mix(np.tile(rgb("40275A"), (len(t), 1)), t, rgb("5E3C78"))
        u, v = tri(p, c["n"]); wv = np.sin(u * 2 * np.pi / .0024) * np.sin(v * 2 * np.pi / .0024)
        a = col * (1 + .10 * (c["mid"] - .5) * 2 + .05 * (c["fine"] - .5) * 2 + .035 * wv)[:, None]; oc = 1 - ss(.25, .8, .5 * c["wide"] + .5 * c["tight"]); a = mix(a, .75 * oc, rgb("160B20"))
        fray = ss(.9, .2, c["edge"] + .5 * (c["fine"] - .5)); a = mix(a, .45 * fray, rgb("8E6BA6"))
        return a, .88, 0, 0.00007 * wv + .00008 * c["fine"], 0

    def m_wrap(s, c):
        a, r, m, h, e = s.m_hood(c); return a * .95, r, m, h, e

    def m_tan(s, c, col="8A6A46"):
        t = c["mid"]; a = rgb(col) * (.82 + .36 * t)[:, None]; oc = 1 - ss(.3, .85, c["tight"]); a = mix(a, .7 * oc, rgb("24170D")); a = mix(a, .6 * c["groove"], rgb("1C120A")); a = mix(a, .4 * c["wear"], rgb("C6A67C"))
        u, v = tri(c["p"], c["n"]); wv = np.sin(u * 2 * np.pi / .0016) * np.sin(v * 2 * np.pi / .0016); return a * (1 + .05 * wv)[:, None], .82, 0, .00004 * wv, 0

    def m_pouch(s, c): return s.m_tan(c, "967350")

    def m_brown(s, c): return s.base(c, rgb("5E3F28"), rgb("160D08"), rgb("A27A52"), .6, .05, .6)
    def m_bronze(s, c): return s.base(c, rgb("75502F"), rgb("1A100A"), rgb("CC9A60"), .38, .8, .8)
    def m_guard(s, c): return s.base(c, rgb("6E5D52"), rgb("17110F"), rgb("C08A55"), .42, .7, .9)
    def m_steel(s, c): return s.base(c, rgb("66788C"), rgb("10151D"), rgb("C3D3E2"), .32, .85, .8)
    def m_metal(s, c): return s.base(c, rgb("36424F"), rgb("0A0E14"), rgb("8FA3B8"), .38, .8, .8)
    def m_silver(s, c): return s.base(c, rgb("AEB3B8"), rgb("23262B"), rgb("F2F4F6"), .26, .9, .6)
    def m_gold(s, c):                                                          # cartridges: brass caps, steel body, dark rings
        a, r, m, h, e = s.base(c, rgb("B8893A"), rgb("2A1B08"), rgb("FFE39A"), .28, .95, .5); p = c["p"]; t = np.where(p[:, 0] > 0, p[:, 1], (p[:, 0] + .148) * .75 + .665); q = np.abs(t - .665)
        a = mix(a, ss(.0205, .0195, q), rgb("A9AFB6") * (1 - .25 * c["mid"])[:, None]); ring = ss(.0014, .0007, np.abs(q - .0207)) + ss(.0011, .0006, np.abs(q - .0245)); a = mix(a, .85 * ring, rgb("1C130A")); return a, r, m, h - .0003 * ring, e
    def m_purple(s, c): return s.base(c, rgb("54408E"), rgb("120B22"), rgb("A596D8"), .36, .5, .7)
    def m_bomb(s, c):
        a, r, m, h, e = s.base(c, rgb("7E4A26"), rgb("1A0D07"), rgb("DCA060"), .34, .85, .6, .5); d = c["p"][:, :2] - (-.2163, .617); q = np.hypot(*d.T); th = np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) * 10; f = np.abs(th - np.round(th)) * 2 * np.pi * q / 10
        front = c["n"][:, 2] > .1; line = np.maximum(ss(.0009, .0004, f) * ss(.0125, .0132, q), ss(.0008, .0004, np.abs(q - .0128))) * front; a = mix(a, .85 * line, rgb("120905"))
        g = np.abs(th - np.floor(th) - .5) * 2 * np.pi * q / 10; stud = ss(.0014, .0009, np.hypot(g, q - .0165)) * front; a = mix(a, stud, rgb("F2C27A")); return a, r, m, h - .0004 * line + .0004 * stud, stud[:, None] * rgb("8A5A20")

    def m_mesh(s, c):
        p = c["p"]; wing = p[:, 1] < .335; ang = np.arctan2(p[:, 0] - .017, p[:, 1] + .133) * .383; u, v = tri(p, c["n"]); d1 = hexcell(u, v, .0026)
        a_, b_ = ang / .0064, p[:, 2] / .0049; e1, e2 = a_ + b_, a_ - b_; f1, f2 = np.abs(e1 - np.round(e1)), np.abs(e2 - np.round(e2)); d2 = .5 - np.minimum(f1, f2)
        d2 = np.maximum(np.abs(e1 - np.floor(e1) - .5), np.abs(e2 - np.floor(e2) - .5)); d = np.where(wing, d2, d1); line = ss(.34, .46, d); shade = np.where(wing, (e1 - np.floor(e1) + e2 - np.floor(e2)) / 2, .5)
        a = mix(rgb("5B459C") * (.72 + .55 * shade + .3 * (c["big"] - .5))[:, None], line, rgb("150F28")); a = mix(a, .75 * (1 - ss(.3, .8, c["tight"])), rgb("0B0816")); return a, .42 + .2 * line, .45, -.00028 * line, 0

    def m_skin(s, c):
        r, u, f = basis(27, -5); p = c["p"]; x, y = p @ r * 1000, p @ u * 1000; N = len(x); g = lambda cx, cy, rx, ry=None: np.exp(-((x - cx) / rx) ** 2 - ((y - cy) / (ry or rx)) ** 2)
        q = np.stack([x, y], 1); line = lambda P, w: ss(w, 0, pdist(q, np.array(P, float)))
        a = np.tile(rgb("C48E6C"), (N, 1)) * (.93 + .14 * c["mid"])[:, None]
        a = mix(a, .40 * np.clip(g(-61, 822, 8) + g(-84, 815, 7) + g(-44, 818, 6) + .5 * g(-65, 792, 8, 4), 0, 1), rgb("B0604A")); a = mix(a, .22 * g(-65, 853, 18, 5) + .30 * g(-61, 827, 3, 6), rgb("E2B490"))
        a = mix(a, .28 * ss(806, 792, y), rgb("8C6552"))                       # shaved jaw
        for P, w, k in (([(-74, 822), (-80, 817), (-86.5, 809), (-86, 802)], 2.8, .5), ([(-54.5, 823), (-48, 820), (-42.5, 814), (-42, 806)], 2.8, .5), ([(-66.8, 850), (-66.2, 843)], 1.7, .4), ([(-62.3, 850), (-62.6, 843)], 1.7, .4), ([(-74, 853.5), (-65, 852.5), (-54, 854)], 1.6, .2),
                        ([(-89, 806), (-88, 797)], 1.4, .3), ([(-72, 798.3), (-65, 797.6), (-58, 799)], 1.8, .35), ([(-65, 791), (-65, 787)], 1.0, .25), ([(-70.6, 820.4), (-68.4, 820.2)], 1.1, .9), ([(-58.4, 820.6), (-56.4, 821.6)], 1.1, .9)):
            a = mix(a, k * line(P, w), rgb("5C2E22"))
        a = mix(a, .85 * (1 - ss(.12, .55, c["wide"])), rgb("2E1712")); a = mix(a, .12 * c["groove"], rgb("4A231A")); r_ = .50 - .08 * g(-61, 824, 8) + .06 * c["fine"]; h = .00006 * c["fine"]
        # grin: lips, dark cavity, two rows of separate teeth
        X = np.array([-83.5, -78, -70, -62, -54, -46.5]); top = np.interp(x, X, [808.6, 811.4, 812.4, 812.2, 813.9, 816]); bot = np.interp(x, X, [808.0, 804.4, 802.0, 802.2, 805.6, 815.2])
        inm = np.minimum(np.minimum(top - y, y - bot), np.minimum(x + 83.5, -46.5 - x)); lip = ss(-2.3, -1.0, inm + .5 * g(-65, 801, 7, 3)); a = mix(a, .65 * lip, rgb("9C5648")); a = mix(a, .5 * ss(-.9, 0, inm), rgb("4A1C1A"))
        m = ss(-.15, .2, inm); v = (y - bot) / np.maximum(top - bot, .3); t = x + 64.6; ed = np.array([0, 4.4, 8.2, 11.4, 14.0, 16.2, 18.2]); at = np.abs(t); near = np.abs(at[:, None] - ed[None]).min(1); k = np.searchsorted(ed, at); mid = (ed[np.clip(k - 1, 0, 6)] + ed[np.clip(k, 0, 6)]) / 2
        wd = np.maximum(ed[np.clip(k, 0, 6)] - ed[np.clip(k - 1, 0, 6)], 1); arc = ((at - mid) / wd * 2) ** 2; up = ss(.40, .46, v - .07 * arc) * ss(1.02, .95, v); lo = ss(.27, .21, v + .05 * arc) * ss(-.02, .06, v)
        tooth = np.maximum(up, lo * .86); sep = ss(.42, .12, near); sh = (1 - .55 * ss(9, 18, at)) * (1 - .22 * ss(.75, 1, v)); tc = rgb("EFE7D6") * sh[:, None]; tc = mix(tc, .62 * sep, rgb("6B4A3A"))
        cav = mix(np.tile(rgb("1C0809"), (N, 1)), tooth, tc); a = mix(a, m, cav); r_ = r_ + m * (.22 + .3 * (1 - tooth) - r_); h = h + m * (-.0008 + .0006 * tooth * (1 - .6 * sep) - .0002 * arc * tooth)
        return a, r_, 0, h, 0

    def m_lens(s, c): return np.tile(rgb("07090C"), (len(c["p"]), 1)), .07, .1, 0, 0
    def m_rim(s, c): return s.base(c, rgb("17191C"), rgb("040506"), rgb("7E868E"), .3, .7, .5)
    def m_glow(s, c):
        """Mint light: white-hot centre in the bomb, finned strip in the nose thruster."""
        p = c["p"]; q = np.hypot(p[:, 0] + .2163, p[:, 1] - .617); k = np.where(p[:, 1] > .4, ss(.0100, .0015, q), .55)
        f = np.abs((p[:, 0] - .043) / .0098 - np.round((p[:, 0] - .043) / .0098)) * .0098; strip = (p[:, 1] < .4) & (p[:, 1] > .211) & (p[:, 2] > 0); fin = ss(.0016, .0009, .0049 - f) * strip; k = np.where(strip, .15 + .75 * ss(.231, .215, p[:, 1]), k)
        a = rgb("4FCB8F") + (rgb("D8FFEA") - rgb("4FCB8F")) * k[:, None]; e = rgb("34B878") + (rgb("A8F5CC") - rgb("34B878")) * k[:, None]; a = mix(a, fin, rgb("10241C")); return a, .35, 0, -.0004 * fin, mix(e, fin, rgb("0A3020"))


def mix(a, m, c): return a + (np.asarray(c, np.float32) - a) * m[:, None]


def pdist(q, P):
    d = np.full(len(q), 9.)
    for a, b in zip(P[:-1], P[1:]):
        e = b - a; t = np.clip(((q - a) @ e) / (e @ e + 1e-18), 0, 1); d = np.minimum(d, np.hypot(*(q - a - t[:, None] * e).T))
    return d


def inside(q, P):
    r = np.zeros(len(q), bool); x, y = q.T
    for (x0, y0), (x1, y1) in zip(P, np.roll(P, -1, 0)):
        c = (y0 > y) != (y1 > y); r ^= c & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-18) + x0)
    return r


TEARS = [((30., 0.), [(36, 784), (44, 791), (50, 786), (58, 793), (69, 791), (66, 785), (71, 780), (62, 779), (56, 773), (50, 775), (46, 779), (39, 777)]),     # torn suit panels: view, outline in mm
         ((0., 0.), [(3, 698), (11, 703), (20, 698), (18, 690), (13, 681), (6, 685)])]

STROKES = """
# view(az,el[,near]) label width(0=polygon)  x,y ...   (mm in the view plane)
@0,0
hood 0 -90,850 -70,890 -45,905 -20,890 -5,868 -14,860 -40,852 -70,832
hood 0 -115,800 -90,775 -60,750 -20,748 2,780 12,812 25,800 28,772 10,740 -10,715 -30,708 -45,690 -60,682 -80,712 -112,755
hood 4 -78,810 -70,798 -55,783 -45,775 -32,775
hood 0 -180,745 -150,748 -125,735 -100,720 -80,700 -65,680 -60,690 -80,715 -110,760 -150,770
hood 3 30,815 45,815
tan 6 -40,680 -20,658 0,642 20,625
tan 0 -88,622 -45,616 -45,605 -88,605
tan 0 8,613 50,622 50,605 8,602
brown 3 -85,595 -45,590
brown 3 -5,588 20,591 55,597
steel 0 -38,618 -25,622 -4,622 -4,600 -14,593 -30,593 -38,600
pouch 0 62,635 68,650 80,655 98,635 105,605 110,575 90,572 66,600
steel 6 -45,664 -20,662
steel 5 -36,650 -18,650
steel 5 -12,667 8,665
green 0 -80,670 -55,665 -50,640 -80,640
green 0 -30,695 -5,695 -8,685 -25,682
green 10 5,700 25,695 40,715
green 12 45,740 70,770 55,795
green 6 30,640 45,645
green 15 -30,560 -10,560
green 16 -60,540 -100,520
green 14 40,540 60,515
green 10 -100,495 -60,512
green 14 -178,625 -130,665
green 12 -120,690 -115,710
green 12 60,725 100,705
green 10 175,560 195,560
bronze 4 -187,640 -180,625 -187,612
bomb 5 -228,635 -215,637 -203,630 -198,618 -203,606
bomb 3 -234,628 -231,617
glow 14 -217,617 -215,617
!glow 21 -216,617 -215.9,617
green 5 -253,619 -241,622
green 5 -248,597 -235,607
green 5 -233,588 -222,598
green 4 -217,588 -213,596
green 4 -221,655 -220,645
green 7 158,567 166,577
green 8 183,592 193,575
green 4 -165,532 -140,500
gold 6 -188,651 -150,680
steel 4 -197,280 -194,298 -175,310 -155,310 -141,297
brown 0 -195,268 -130,283 -132,272 -160,262 -195,262
steel 4 160,285 168,301 185,304 205,297 213,280
brown 0 148,280 155,270 212,268 210,260 180,262 148,272
green 14 -175,290 -155,290
green 10 -170,325 -155,320
green 12 175,290 195,285
green 6 178,313 185,315
wrap 0 135,360 185,365 190,330 158,325
guard 4 -175,343 -148,343
@180,0
hood 0 -20,815 30,830 90,825 125,800 125,775 90,784 70,772 60,748 30,768 -10,792 -28,808
hood 0 5,845 90,845 90,880 60,905 30,900 5,870
hood 3 -40,815 -30,815
hood 0 110,770 140,757 150,772 160,770 190,740 175,765 150,790 120,790
tan 8 22,728 -36,665
tan 0 -55,632 85,632 85,614 -55,614
tan 3 -55,605 85,605
pouch 0 -95,650 -65,650 -60,600 -90,575 -108,580 -105,620
green 14 0,740 40,730
green 20 10,690 60,680
green 10 -40,760 -45,700
green 30 -20,570 50,570
green 20 60,530 130,500
green 16 -60,530 -100,480
green 14 -70,740 -80,710
green 14 95,710 110,670
silver 3 -80,770 -70,776 -57,773
green 8 145,415 148,370
guard 0 155,440 170,440 182,425 180,370 172,365 165,405
green 8 -140,405 -132,390
guard 0 -165,435 -152,442 -155,425 -165,395 -178,390 -175,415
wrap 14 -165,370 -145,365
gold 8 135,650 200,612
silver 2 128,676 150,663 180,645 215,628
purple 0 105,743 125,740 138,720 138,702 118,708 105,730
green 12 180,570 178,560
@270,0
hood 0 15,850 35,870 100,870 100,790 75,790 50,790 35,830
hood 0 -60,800 0,830 30,815 58,780 52,740 45,700 30,682 30,720 20,755 0,762 -5,800 -20,815
hood 5 -40,785 -25,792 -8,780 -8,760 -20,745
green 14 -60,500 -20,490
@90,0
tan 0 88,635 104,635 104,608 88,608
silver 0 14,591 45,592 45,581 14,581
green 20 80,560 85,540
hood 0 -10,850 -30,870 -80,860 -30,840 -20,800
@90,0
gold 7 27,703 16,632
silver 2 44,728 36,690 32,605
gold 7 53,697 45,655
green 5 25,572 40,572
@45,0
gold 7 118,700 142,634
purple 0 112,690 112,670 119,655 125,668 119,690
purple 5 125,642 132,642
bronze 4 130,622 141,617 150,613
silver 5 150,591 157,590 155,581
green 6 139,600 146,600
@180,0
purple 0 -140,680 -128,660 -140,635 -155,628 -165,645
green 8 -118,710 -126,694
green 7 -160,570 -172,583
@75,0
green 3 8,742 26,739
green 3 66,603 80,601
purple 4 92,712 97,712
silver 3 -5,762 -4,748 8,746 22,749 34,755 38,764 30,769 18,765 6,764 -4,763
purple 0 34,745 45,758 62,765 80,752 88,740 75,730 60,731 45,729 36,735
gold 9 91,695 80,650
silver 2 80,728 81,640 84,598
@30,0
green 4 26,645 45,648
silver 3 54,760 55,747 66,746 80,752 85,762
purple 0 92,755 97,757 120,748 138,730 125,723 110,732 97,738 91,748
silver 2 146,730 158,695 180,640
@50,0
steel 6 140,300 145,285 146,272
steel 2 108,303 125,306 140,304
brown 6 80,270 100,268 160,264
wrap 0 110,360 155,370 170,330 145,325
@310,0
steel 7 -128,295 -130,278
brown 6 -150,268 -120,266 -95,267 -75,280
@340,30
green 0 -105,433 -82,437 -81,415 -88,410 -100,416 -110,427
silver 3 -88,488 -100,468 -108,448 -118,430
silver 0 -140,451.5 -130,453 -117,440 -122,433 -133,444
silver 3 -135,470 -110,476 -102,479
silver 3 -138,468 -132,457
green 0 -140,405 -115,400 -112,392 -145,395
@300,15
silver 2 -78,490 -76,468
silver 2 -75,498 -55,495 -43,491
mesh 0 -69,487 -59,484 -66,474 -72,476
purple 0 -95,515 -80,515 -70,505 -85,497 -100,500 -105,507
purple 0 -103,484 -85,488 -83,470 -90,468
purple 0 -100,534 -70,529 -80,523 -100,526
green 0 -60,478 -42,478 -30,468 -50,468 -62,470
green 5 -50,455 -20,455
green 6 -100,455 -85,435
@20,30
green 0 52,430 62,428 82,418 83,412 76,404 60,405 52,418
silver 3 56,485 68,465 78,445 89,422
silver 3 97,480 95,455 94,432
purple 0 100,455 112,463 108,448 101,442
green 0 85,405 100,400 108,392 90,387 80,395
@60,15
mesh 0 40,482 50,488 54,478 52,470 42,477
purple 0 40,498 60,520 85,510 90,497 60,499 45,497
purple 0 65,490 85,490 86,480 72,470 64,474
purple 0 32,482 38,476 48,468 55,465 45,463 34,472
purple 1.5 57,492 58,470
silver 2.5 28,485 36,492 46,499
green 8 75,440 85,470
@330,0
green 0 -127,505 -95,500 -97,490 -118,477 -127,480
guard 0 -138,507 -143,485 -148,460 -137,459 -135,480 -134,492
guard 0 -132,472 -122,469 -92,493 -90,490 -105,475 -118,450 -122,452 -128,459
green 0 -150,448 -125,443 -125,425 -145,415 -152,430
guard 4 -161,450 -158,430 -152,415 -145,408 -130,416 -114,431
guard 0 -150,405 -135,405 -130,396 -155,388 -160,360 -163,400
mesh 0 -150,385 -140,390 -133,380 -142,355 -155,355
guard 0 -175,420 -169,420 -168,370 -178,370
green 0 -130,396 -118,412 -118,400 -132,360 -137,365
@30,0,2
green 0 76,481 98,484 98,465 85,461
guard 0 103,490 112,488 117,465 122,440 112,447 103,445 98,452 104,465
guard 0 62,482 68,470 85,445 96,432 97,445 90,458 75,474
green 0 120,460 130,462 134,447 125,447
green 0 105,430 130,435 135,420 120,410 106,420
guard 4 103,413 120,405 137,404 141,420 146,440
guard 0 142,400 155,385 164,378 158,400 151,440 147,400
mesh 0 120,391 130,385 145,374 152,373 150,382 135,387
green 0 108,400 125,386 140,371 128,379
green 0 165,430 175,410 178,390 168,387 160,410
wrap 0 130,366 150,370 180,380 188,370 195,345 150,340
@60,25
metal 9 95,22 160,42 230,57
metal 1.5 120,-35 180,-20 230,-6
metal 4 7,170 11,130 9,88
metal 2 9,78 -2,20 -12,-8
metal 1.5 92,117 110,121 150,147
metal 3 152,150 225,76
metal 3 238,45 243,20 234,-5 232,-50
steel 0 192,-95 240,-60 285,-47 290,-85 200,-112
steel 6 185,-112 140,-135 110,-150
metal 7 140,50 170,60
metal 2.5 36,165 52,133 150,164
metal 8 150,-65 165,-92
metal 5 5,-3 30,5
metal 4 22,77 38,72
metal 6 55,110 68,97
@300,25
metal 9 -82,28 -150,50 -215,67
metal 1.5 -210,2 -160,-13 -122,-24
metal 4 -14,165 -17,130 -8,90
metal 1.5 -4,85 5,45 25,0
metal 1.5 -92,120 -140,151
metal 3 -150,152 -210,95
metal 3 -222,50 -227,30 -218,5 -215,-45
steel 0 -272,-42 -200,-52 -175,-95 -268,-75
steel 6 -165,-100 -130,-120 -100,-138
metal 6 -125,61 -155,71
metal 2.5 -140,164 -45,140 -27,168
metal 7 -150,-70 -160,-85
metal 4 -8,5 12,8
@0,75
metal 14 5,80 20,10 20,-90 40,-140
bronze 10 -18,-126 -18,-154
metal 14 -20,-80 -20,-112
metal 12 107,-92 107,-112
bronze 9 107,-122 107,-138
steel 2.5 -130,-60 -130,-125 -122,-175
steel 3 -87,0 -87,-175
steel 2 42,-40 42,-175
steel 2 122,-60 122,-160
metal 10 -60,20 -60,-30
metal 5 -120,-55 -110,5 -170,-15
metal 5 60,10 100,10 150,-5 190,-40
metal 4 115,-20 65,-50
@27,-5
skin 0 -70,834 -62,835 -56,828 -52,824 -40,826 -41,812 -45,796 -51,790 -68,789 -80,793 -90,810 -93,824 -83,821 -74,826
skin 0 -88,850 -75,856 -60,857 -46,855 -60,848 -65,843 -72,847 -80,849
hood 1.5 -103,830 -100,812 -88,791 -80,786 -66,784 -50,785
hood 1.5 -98,845 -90,853 -76,859.5 -62,861.5 -48,860.5 -36,855 -30,847 -26,835
hood 1 -38,853 -34,846
skin 1 -98,826 -92,821 -83,819.5 -75,820.5 -71,826
skin 1 -57,826 -52,823.5 -44,823.5 -38,827
skin 1 -92,849.5 -83,851 -74,848.5 -69,843
skin 1 -61,843 -57,850 -48,854 -42,852
hood 1.5 -33.5,834 -35,820 -36,805 -42,794
rim 1.2 -95.5,836 -92,844 -83,848.5 -73,845 -69,836 -72,826 -82,822.5 -91,826 -95.5,836
rim 1.2 -60.5,839 -57,848 -48,851.5 -39,848 -35.5,839 -38,830 -48,826.5 -57,830 -60.5,839
rim 2 -70,839 -60,839
lens 14 -83,836 -82,836
lens 14 -48.5,839 -47.5,839
!skin 0 -100,838 -95,843.5 -88,850.5 -75,856.5 -62,858.7 -50,857.7 -42,854.5 -36,848 -35,838 -36,825 -37.5,805 -44,795 -50,788 -68,786 -80,790 -87,797 -93,810 -98,825
!hood 0 -106,834 -100,838 -95,843.5 -88,850.5 -75,856.5 -62,858.7 -50,857.7 -42,854.5 -36,848 -31,838 -25,840 -28,858 -45,870 -75,870 -100,858 -110,840
!rim 3.4 -71,838.6 -59,838.8
!rim 0 -69.3,835.4 -69.6,838.2 -70.6,840.9 -72.2,843.3 -74.3,845.3 -76.9,846.8 -79.7,847.7 -82.7,848.0 -85.7,847.7 -88.5,846.8 -91.1,845.3 -93.2,843.3 -94.8,840.9 -95.8,838.2 -96.1,835.4 -95.8,832.6 -94.8,829.9 -93.2,827.5 -91.1,825.5 -88.5,824.0 -85.7,823.1 -82.7,822.8 -79.7,823.1 -76.9,824.0 -74.3,825.5 -72.2,827.5 -70.6,829.9 -69.6,832.6
!rim 0 -34.5,839.0 -34.8,841.8 -35.8,844.5 -37.5,846.9 -39.6,848.9 -42.2,850.4 -45.1,851.3 -48.1,851.6 -51.1,851.3 -54.0,850.4 -56.6,848.9 -58.7,846.9 -60.4,844.5 -61.4,841.8 -61.7,839.0 -61.4,836.2 -60.4,833.5 -58.7,831.1 -56.6,829.1 -54.0,827.6 -51.1,826.7 -48.1,826.4 -45.1,826.7 -42.2,827.6 -39.6,829.1 -37.5,831.1 -35.8,833.5 -34.8,836.2
!lens 0 -71.7,835.7 -72.0,837.9 -72.8,840.1 -74.1,842.0 -75.8,843.6 -77.9,844.8 -80.2,845.5 -82.6,845.8 -85.0,845.5 -87.3,844.8 -89.4,843.6 -91.1,842.0 -92.4,840.1 -93.2,837.9 -93.5,835.7 -93.2,833.5 -92.4,831.3 -91.1,829.4 -89.4,827.8 -87.3,826.6 -85.0,825.9 -82.6,825.6 -80.2,825.9 -77.9,826.6 -75.8,827.8 -74.1,829.4 -72.8,831.3 -72.0,833.5
!lens 0 -37.1,839.1 -37.4,841.4 -38.2,843.5 -39.5,845.5 -41.3,847.1 -43.4,848.3 -45.7,849.0 -48.2,849.3 -50.7,849.0 -53.0,848.3 -55.1,847.1 -56.9,845.5 -58.2,843.5 -59.0,841.4 -59.3,839.1 -59.0,836.8 -58.2,834.7 -56.9,832.7 -55.1,831.1 -53.0,829.9 -50.7,829.2 -48.2,828.9 -45.7,829.2 -43.4,829.9 -41.3,831.1 -39.5,832.7 -38.2,834.7 -37.4,836.8
# '!' = exact shape in the view plane (straight, crisp borders on the flat wings)
@60,25
!mesh 0 75,28 78,50 78,67 74.5,81 85,97 86,109 103,115 152,145 184,118 224,84 226,72 192,61 173,68.5 159,63 131,57 127,39 84,26
!mesh 0 95,12 174,33 222,44 236,35 241,20 234,1 229,-6 127,-36 106,-31 61,-19 64,-6 80,4
!mesh 0 160,-33 227,-13 230,-30 229,-56 187,-89 163,-57 158,-45
!mesh 0 15,165 16,120 15,86 38,79 42,100 44,116 64,131 50,131 33,170 22,180
!mesh 0 14,69 37,49 33,29 24,11 -6,-4 4,29 10,51
!mesh 0 173,174 197,150 195,139 175,149
!mesh 0 -32,155 -4,164 4,130
!mesh 0 272,-6 285,-34 266,-42
!bronze 0 45,115 68,131 83,127 87,111 82,92 75,81 79,68 73,31 58,40 43,42 40,60 41,76 45,96
!metal 0 49,114 67,121 73,112 61,84 48,95
!metal 1.2 48,78 47,42
!metal 1.2 57,77 53,42
!bronze 0 42,42 95,14 38,0
!metal 0 47,34 82,16 43,5.5
!bronze 2 44,8 62,19
!bronze 2 45,30 56,22
!bronze 6 66,-2 54,-16
!bronze 0 104,-37 120,-38 149,-35 151,-48 126,-54 115,-59 101,-48
!bronze 6 68,-31 66,-41
!bronze 8 40,-23 48,-18
!bronze 6 166,145 198,119
!metal 5 176,136 181,131
!metal 5 188,125 194,119
!bronze 5 257,8 247,-18 243,-50
!bronze 4 262,8 266,-5 262,-42
@300,25
!mesh 0 -209,84 -207,96 -145,152 -87,122 -76,115 -64,95 -66,80 -60,38 -69,34 -114,51 -116,64 -152,76 -160,76 -172,68
!mesh 0 -208,55 -82,21 -47,-8 -92,-20 -120,-25 -216,6 -226,32 -218,51
!mesh 0 -214,0 -143,-21 -142,-48 -173,-77 -210,-49
!mesh 0 -22,170 -19,124 -12,94 -31,86 -38,118 -52,128 -42,138
!mesh 0 -26,61 -7,72 18,16 -12,23
!mesh 0 -166,178 -186,161 -184,142 -167,150
!mesh 0 -5,158 24,155 -3,128
!mesh 0 -256,-2 -262,-24 -250,-28
!bronze 0 -78,124 -64,138 -41,123 -37,96 -30,80 -28,52 -56,43 -64,82 -64,95 -76,115
!metal 0 -60,118 -44,116 -41,98 -49,88 -60,104
!metal 1.2 -41,90 -34,55
!metal 1.2 -48,88 -40,52
!bronze 0 -70,25 -33,50 -20,20 -22,8
!metal 0 -62,24 -36,43 -28,16
!bronze 2 -50,31 -32,16
!bronze 6 -62,14 -40,-6 -22,-11
!bronze 0 -136,-27 -110,-26 -92,-23 -94,-46 -108,-43 -134,-39
!bronze 5 -84,-38 -86,-32
!bronze 6 -52,-21 -47,-28
!bronze 6 -188,126 -163,147
!metal 5 -183,126 -178,132
!metal 5 -171,138 -167,143
!bronze 5 -241,18 -232,0 -230,-36
!bronze 4 -254,8 -247,-12 -245,-32
@0,75
!mesh 0 132,6 190,-22 198,-4 187,8 142,19 121,19
!mesh<286 0 48.5,168 48.5,4 70,19 98,23 121,19 142,19 142,98 74,98 72,168
!steel<286 0 77.5,46 80,42 91,42 93.5,46 93.5,94 77.5,94
!steel<286 0 108.5,37 111,33 120,33 122.5,37 122.5,96 108.5,96
!mesh 0 -128,40 -115,40 -115,85 -128,70
!steel 18 -104,50 -104,85
!mesh 0 -178,-31 -142,-11 -142,-37
!mesh 0 133,-11 168,-30 133,-39
!bronze 3 75,-47 75,-25 89,-17 106,-32 104,-36
!steel 12 94,-42 94,-42.1
!bronze 3 -119,-14 -113,-8 -106,-14 -105,-32 -112,-42 -120,-34 -119,-14
!steel 9 -112,-18 -112,-30

@340,30
green 2 -64,480 -68,450 -72,425 -78,405
!silver 0 -135,478 -101,480 -94,489 -86,490 -98,456 -117.7,430 -125,428.6 -135.5,442 -146,449 -134,456 -138,468
!mesh 0 -126,463 -119,467.7 -102.6,467 -104,460 -110,449 -117.7,446.4 -123,454.6
!mesh 0 -143.7,442 -140,441 -134,433 -145,423 -149,423
!bronze 0 -91,490 -66,490 -67,482 -70.4,456 -74.5,441 -75.2,430 -77.3,416 -82,407 -91.6,400 -102.6,400.5 -108,406.7 -120.4,423 -117.7,431.4 -108,438 -98.5,450.5 -94.4,465.6
!mesh 0 -82,486 -78.6,486 -81,471 -84.8,470.4 -85.9,475
!mesh 0 -73.8,486 -70.8,484 -73.8,471 -77.7,471.8
!mesh 0 -88.9,465.6 -72.5,465.6 -74.5,457.4 -79.3,448.5 -91.6,443.3 -96,444.4 -97.4,449.9
!scale 0 -108,434.8 -78,440.7 -77.7,430 -80,412 -86.2,406 -94.4,404 -99.2,410.8 -108,412 -115,423 -115,427
@20,30
green 2 31,480 37,455 43,430 50,405
!silver 0 50,489 58.6,489 65.5,478 93,473 94,482 102.5,482 104,458 112,448 105,441 99.5,423 94,412 90,415 84.6,423 72,440 62.7,461.5
!mesh 0 70.3,465.6 90,461.5 89.9,434 88.8,426 82,438
!mesh 0 105,438 112,446 119.5,420.4 106.5,423 102.4,428.6
!bronze 0 34.6,483.4 40,489 49,489 62.7,461.5 72.3,439.6 84.6,423 89.4,413.6 80.5,400 72.3,398 72.3,391.6 64,394.4 53,405 45.6,423 45.6,435.5 40,454.6
!mesh 0 41,483 47,474 48,466 41.5,476
!mesh 0 47.7,485 56.5,467.6 54,466 45,483
!mesh 0 45,461 57.3,461 68.5,443.7 68,437 49.7,441.6
!scale 0 46.3,435 64,430 81.2,422 86.7,413 79,401.2 67.6,404 62.8,403.3 53,408 47,423
@30,0
!brown 3.6 -8,677 24,674 61,682.5
!brown 2.6 53.5,677 56,662
!brown 2.6 64,684 65,658
!brown 0 8,640 14,634 36,653 30,660
!steel 5 25.5,641 27,629
!steel 6.5 27,672 27.1,672
!green 0 157,437 158,402 174,377 182,385 176,410 165,432
@330,0
!mesh 0 -152,390 -139,392.5 -136,396 -149,346 -158,346
@340,30
green 1.5 -122,420 -108,403 -98,398
@180,0
green 14 158,310 158,287
green 5 150,322 170,318
brown 5 138,284 150,282
brown 5 165,277 195,268
green 0 -184,302 -160,303 -160,282 -181,282
green 6 -183,317 -165,312
tan 8 22,728 36,745
green 4 -185,606 -165,602
gold 6 -150,699 -180,622
!glow 6 -36,219 -28,219
!glow 6 -15,219 -7,219
@90,0
green 8 30,310 40,295
green 6 25,284 40,278
green 6 60,300 70,290
steel 7 10,300 13,276
metal 8 0,250 60,255
silver 2.5 73,725 66,700 60,672
gold 6 81,690 70,640
gold 4 50,702 55,702
hood 5 -57,693 -50,700
purple 3 57,713 62,706
silver 2 58,665 48,640 42,622
bronze 3 18,614 26,613
bronze 3 48,616 56,611
green 3 40,600 52,598
purple 3 56,650 56,630
purple 3 25,655 24,640
@200,0
purple 8 85,702 100,706
silver 2 86,697 118,678 160,643 198,616
gold 6 108,691 172,650
gold 6 100,671 145,645
bronze 5 165,622 170,610
silver 6 108,745 125,738 133,745
silver 5 193,628 205,622
@0,0
green 4 -172,652 -150,662
green 6 -135,478 -110,492
!glow 0 4,215.5 4,229 82,230 82,215.5
!glow 1.3 0,206.5 86,207
@0,75
steel 2 110,-150 110,-175
@35,0
!mesh 0 -264.5,131 -203,142 -176,138 -178,113 -203,105 -261,99 -278,115
@325,0
!mesh 0 292,131 231,142 204,138 206,113 231,105 289,99 306,115
@180,0
brown 4 152,278 163,275
brown 4 -178,273 -160,275
@200,0
hood 4 112,705 116,705
@0,0
!green 0 -182,644 -178,652 -160,664 -140,676 -140,650 -180,640
@270,0
green 5 2,735 5,714
green 4 -58,727 -30,731
purple 3 -78,707 -68,706
green 10 13,503 8,488
@315,0
green 4 -28,650 -22,651
!green 0 -84,712 -66,716 -45,690 -60,694 -84,703
@60,0
!green 0 -22,797 -14,806 2,809 25,811 40,806 45,795 20,790 -14,790
!green 0 44,674 58,677 64,684 78,684 78,650 60,652 42,660
@180,0
!tan 0 -50,662 -18,708 2,731 28,757 34,762 52,752 46,745 22,713 5,694 -12,676 -35,650
@90,0
!green 0 13,418 27,434 45,402 48,384 40,376 28,378 18,398
@75,0
hood 1.5 -119,828 -118,818
hood 1.5 -120,846 -114,850
!skin 0 -84,851 -66,851 -54,843 -46,826 -46,812 -62,818 -82,818 -85,822.5 -81,825.5 -78.3,830 -77.6,836 -79,841 -82.5,845.5
!rim 2.4 -79,838 -60,841.5 -50,843
@330,0
!skin 0 -6,826 3,840 11,847 12.2,840 12.2,828 14,821 8,816 -6,818
!rim 2.2 14,834 0,832
@60,0
!brown 3 14,666 30,661.5 46,656.5 62,654
!green 0 18.8,645.5 34,646 33,631 22,630
!tan 0 -4,617 -3.2,600 -1,596.5 6,596.5 6,618
!green 0 -43,722 -30,712 -34,699 -50,697 -51,703
hood 2 -62,698 -60,695
@0,0
!green 0 -166,392 -157,404 -142,404 -138,346 -164,346
!mesh 0 -177,390.5 -163,393 -157,376 -158,346 -169,346
!green 0 -190,447 -189,427 -182,413 -176,411 -166,415 -156,425 -149,433 -145,447
@330,0
!purple 0 -190,667 -187,653 -163,681 -160,690 -172,692 -178,694
!green 0 -163,681 -187,653 -175,640 -150,655
@90,0
!bronze<191 0 14,628 27,628 27,631 60,631 60,622 62,609 14,609
!gold<202 0 35,641 42,641 41,622 36,618
!green<191 0 14,609 62,609 62,592.5 14,592.5
green 3 -7,567 -2,566
@60,25
brown 3 -115,305 -108,305
@0,0
!tan 0 -93,612 -43,606 -41.5,593 -58,594.5 -72,597 -86,600.5
!tan 0 -68,629.5 -52,625.5 -43,623 -43,617 -68,622
@0,0
!steel 0 -47.5,667 -42,669.5 -27,669.5 -18,664 -18,660.5 -38,660.5 -36.5,655 -16,654.5 -15.5,648.5 -24,647 -33,646.5 -41,655
!tan 0 -27,671 -17,663.5 -17,660 -14,655 -14.5,646 -6,647 -1.5,652 -2,656 -14,669 -20,672
@340,40
green 4 130,300 135,285
green 4 146,295 150,284
green 2 170,292 174,288
steel 4 149,263 157,268
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("io", nargs="*"); ap.add_argument("--res", type=int, default=4096); a = ap.parse_args()
    src = a.io[0] if a.io else None; out = a.io[1] if len(a.io) > 1 else ROOT / "models/green_goblin.glb"
    if src is None:
        src = Path(tempfile.mkdtemp()) / "base.glb"; src.write_bytes(subprocess.run(["git", "-C", str(ROOT), "show", BASE], capture_output=True, check=True).stdout)
    Painter(src, a.res).run(out)
