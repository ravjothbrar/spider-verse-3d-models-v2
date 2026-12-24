#!/usr/bin/env python3
"""In-place refinement of models/miles_morales.glb: fair the surface (sculpted web crumbs, eye rims, knees), then repaint
everything from 3D fields so paint and normal map agree. Topology and UVs are untouched.
    python3 pipeline/chars/miles_morales/refine.py [input.glb] [output.glb]
Default input is the committed base GLB (git show bb14404:models/miles_morales.glb). Metres, Y up, +Z front; sg = +1 for the arm/leg on +X."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "pipeline"))
from glbio import GLB, unit

BASE = "bb14404:models/miles_morales.glb"
RES = 4096                 # albedo atlas; normal / ORM / emissive are stored at half size
TEXEL = .000636 / 2        # metres per 4K texel
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)
SUIT, KNIT, RED, WEB, INK = rgb("090F25"), rgb("121B39"), rgb("DE1A20"), rgb("9AA3B4"), rgb("2A060B")
X0 = -.0086                # symmetry plane of the head


def noise(p, cell, seed=0):
    """Smooth value noise in [-1, 1]."""
    R = np.random.default_rng(seed).uniform(-1, 1, (32, 32, 32)); q = p / cell + 100.3; i = np.floor(q).astype(int); f = q - i; f = f * f * (3 - 2 * f); o = np.zeros(len(p))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                o += R[(i[:, 0] + a) % 32, (i[:, 1] + b) % 32, (i[:, 2] + c) % 32] * abs(1 - a - f[:, 0]) * abs(1 - b - f[:, 1]) * abs(1 - c - f[:, 2])
    return o


def sd_poly(P, V):
    """Signed distance (+ inside) of points to a closed polygon."""
    d = np.full(len(P), 9.); ins = np.zeros(len(P), bool)
    for a, b in zip(V, np.roll(V, -1, 0)):
        e = b - a; w = P - a; t = np.clip((w @ e) / (e @ e + 1e-18), 0, 1); d = np.minimum(d, np.hypot(*(w - t[:, None] * e).T))
        c = (a[1] <= P[:, 1]) != (b[1] <= P[:, 1]); xi = a[0] + (P[:, 1] - a[1]) * e[0] / (e[1] if e[1] else 1e-18); ins ^= c & (P[:, 0] < xi)
    return np.where(ins, d, -d)


def spline(V, n=12):
    """Catmull-Rom through open control points (linear at the ends)."""
    V = np.asarray(V, float); Q = np.vstack([2 * V[0] - V[1], V, 2 * V[-1] - V[-2]]); t = np.linspace(0, 1, n, endpoint=False)[:, None]; o = []
    for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:]): o.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(o + [V[-1:]])


def soft(x, xs, ys, sig):
    """Piecewise-linear profile with its corners rounded off (sig in the units of x)."""
    g = np.linspace(xs[0] - .05, xs[-1] + .05, 1500); return np.interp(x, g, gaussian_filter1d(np.interp(g, xs, ys), sig / (g[1] - g[0])))


class Frame:
    """Yawed torso frame: centre and heading per height. lx = character's left (+X), lz = out of the chest."""
    Y = [.55, .60, .63, .69, .75, .81, .86, .90, .94, .965, .985, 1.0]
    C = np.array([(-.010, .015), (-.013, .012), (-.017, .010), (-.018, .018), (-.012, .018), (-.006, .008), (-.004, .000), (.000, -.002), (.000, -.004), (-.003, .002), (-.006, .012), (-.008, .018)])
    A = [12, 14, 18, 22, 22, 22, 22, 22, 20, 13, 5, 2]
    ys = np.arange(.5, 1.05, .002); g = lambda v, Y=Y, ys=ys: gaussian_filter1d(np.interp(ys, Y, v), 6)
    cx, cz, yaw = g(C[:, 0]), g(C[:, 1]), np.radians(g(A))

    def __call__(s, p):
        f = lambda v: np.interp(p[:, 1], s.ys, v); dx, dz, a = p[:, 0] - f(s.cx), p[:, 2] - f(s.cz), f(s.yaw); return dx * np.cos(a) + dz * np.sin(a), dz * np.cos(a) - dx * np.sin(a)
TORSO = Frame()


class Limb:
    """Curved bone axis; coords -> arc length t from the top, angle (deg, 0 = given reference direction, + toward the front), radius."""
    def __init__(s, C, ref):
        C = np.asarray(C, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; t = np.arange(0, L[-1], .002)
        r = lambda A, k: gaussian_filter1d(np.stack([np.interp(t, L, A[:, i]) for i in range(3)], 1), k, axis=0, mode="nearest")
        s.C, s.t = r(C, 5), t; s.T = unit(np.gradient(s.C, axis=0)); R = r(np.asarray(ref, float), 12); s.R = unit(R - s.T * (R * s.T).sum(1, keepdims=True)); s.B = np.cross(s.T, s.R); s.K = np.gradient(s.T, axis=0) / .002

    def __call__(s, p, front):
        i = cKDTree(s.C).query(p)[1].astype(float); n = len(s.C); at = lambda A, i: np.stack([np.interp(i, np.arange(n), A[:, k]) for k in range(3)], 1)
        for _ in range(5): d = p - at(s.C, i); i = np.clip(i + (d * at(s.T, i)).sum(1) / np.maximum(1 - (d * at(s.K, i)).sum(1), .4) / .002, 0, n - 1)
        d = p - at(s.C, i); u, v = (d * at(s.R, i)).sum(1), (d * at(s.B, i)).sum(1) * front; return i * .002 + 0 * u, np.degrees(np.arctan2(v, u)), np.hypot(u, v)


class Painter:
    def __init__(s, src, raster=None):
        s.g = g = GLB(src); s.U = g.U.astype(float); s.W = g.weld[g.F]; s.n = len(g.U); s._raster = raster
        s.E = np.unique(np.sort(np.vstack([s.W[:, [0, 1]], s.W[:, [1, 2]], s.W[:, [2, 0]]]), 1), axis=0)

    # ---- geometry ----------------------------------------------------------------------------------------------
    def lap(s, U):
        """Umbrella Laplacian with 1/length weights scaled to 1/m^2."""
        a, b = s.E.T; l = np.maximum(np.linalg.norm(U[a] - U[b], axis=1), 2e-4); w = 1 / l; A = sp.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (s.n, s.n)).tocsr()
        m = sp.coo_matrix((np.r_[l, l], (np.r_[a, b], np.r_[b, a])), (s.n, s.n)).tocsr(); W = np.asarray(A.sum(1)).ravel(); m = np.asarray(m.sum(1)).ravel()
        return sp.diags(4 / m) @ (A - sp.diags(W))

    def fair(s, lam, it=2):
        """Low-pass the surface: minimise |x - x0|^2 + (lam / 2pi)^4 |Lap x|^2 with a cutoff wavelength per vertex (metres)."""
        for _ in range(it):
            L = s.lap(s.U); A = sp.identity(s.n) + L.T @ sp.diags((lam / (2 * np.pi)) ** 4) @ L; s.U = splu(A.tocsc()).solve(s.U)

    def geometry(s):
        U0 = s.U.copy(); x, y, z = s.U.T; u = abs(x - X0)
        hand = (ss(.565, .545, y) * (abs(x) > .10) * (y > .45))
        lam = np.full(s.n, .028)
        lam = lam + (.060 - lam) * ss(.055, .035, abs(y - .325)) * (abs(x) < .15)                                                        # knees
        lam = lam + (.030 - lam) * ss(.050, .030, abs(y - .05)) * ss(.018, .030, y)
        lam = lam * (1 - hand) + .006 * hand; foot = y < .022; lam = np.where(foot, .010, lam); s.fair(s.diffuse(lam, 4)); s.N = s.vnorm()
        d = s.U - U0; s.U = U0 + .15 * d + .85 * s.N * (d * s.N).sum(1, keepdims=True)                                                    # move along the normal only: texel density stays put
        s.N = s.vnorm(); s.slide(None, None, 60); s.head(U0)
        s.N = s.vnorm(); sd = s.lens(s.U)[0]; front = (s.U[:, 2] > .02) & (s.U[:, 1] > 1)                                                      # raised rim, gently domed lens
        s.U += s.N * (front * (.0010 * np.exp(-((sd + .0023) / .0036) ** 2)))[:, None]
        s.U[:, 1] -= s.U[:, 1].min(); print("max move mm", np.abs(s.U - U0).max() * 1000); s.g.set_positions(s.U); s.g.U = s.U.astype(np.float32); s.shade(hand)
        for k, cap in enumerate((.0015, .0015, .002, .003, .003, .004, .004, .004)):                                                       # flatten folded slivers: relax them, and fair what stays folded together with its surroundings
            q = s.g.unfold(cap=cap); s.U[s.g.weld] = s.g.P; print("folded %d -> %d" % q[:2]); s.shade(hand); f = s.g.folded()
            if not f.any(): break
            w = np.zeros(s.n); w[s.W[f].ravel()] = 1; w = np.minimum(s.diffuse(w, 4) * 5, 1); V = s.U.copy(); s.fair(np.where(w > .02, .004 + .003 * k, 0) * w, 1); d = s.U - V; s.U = V + d * np.minimum(1, .002 / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)); s.U[:, 1] = np.maximum(s.U[:, 1], 0); s.g.P = s.U[s.g.weld].astype(np.float32); s.shade(hand)
        s.g.unfold(cap=.003); s.U[s.g.weld] = s.g.P; s.U[:, 1] -= s.U[:, 1].min(); s.g.set_positions(s.U); s.g.U = s.U.astype(np.float32); s.shade(hand); print("folded in the end", s.g.folded().sum())

    def shade(s, hand):
        """Vertex normals: a little smoothed on the suit, exact on the hands."""
        n = s.vnorm(); s.N = unit(s.diffuse(n, 3) * (1 - hand)[:, None] + n * hand[:, None]); s.g.N = s.N[s.g.weld].astype(np.float32); s.g.tangents()

    def head(s, U0):
        """Refit the mask as one smooth, mirror-symmetric radial surface (spherical harmonics); the sculpted eye rims are left out of the fit."""
        from scipy.special import lpmv
        C = np.array([X0, 1.045, .040]); L = 9
        def basis(P):
            d = unit(P - C); th, ph = np.clip(d[:, 1], -1, 1), np.arctan2(d[:, 0], d[:, 2]); return np.stack([lpmv(m, l, th) * np.cos(m * ph) / (np.abs(lpmv(m, l, np.linspace(-.99, .99, 50))).max()) for l in range(L + 1) for m in range(l + 1)], 1)     # cos terms only = symmetric
        h = s.jaw(U0); k = np.nonzero((h > .004) & (U0[:, 1] > .985) & (np.linalg.norm(U0 - C, axis=1) < .12))[0]; P = U0[k]; r = np.linalg.norm(P - C, axis=1); sd = s.lens(P)[0]; f = P[:, 2] > .02
        w = np.where(f & (sd > -.008) & (sd < .003), .02, 1.) * np.where(f & (sd >= .003), .5, 1.); a, b = s.E.T; ln = np.bincount(np.r_[a, b], np.tile(np.linalg.norm(U0[a] - U0[b], axis=1), 2), s.n); w = w * ln[k]; A = basis(P)
        for _ in range(4): W = np.sqrt(w)[:, None]; c = np.linalg.lstsq(np.vstack([A * W, np.sqrt(w.sum() * 1e-6) * np.eye(A.shape[1])]), np.r_[r * W[:, 0], np.zeros(A.shape[1])], rcond=None)[0]; e = A @ c - r; w = w / (1 + (e / .0015) ** 2)
        print("head fit: median error mm", np.median(abs(e)) * 1000); m = ss(.004, .022, h[k])[:, None] * np.where(P[:, 2] < .045, ss(.992, 1.022, P[:, 1]), ss(.985, .998, P[:, 1]))[:, None]; mm = np.zeros(s.n); mm[k] = m[:, 0]
        def project(m): Q = s.U[k]; s.U[k] = Q * (1 - m) + (C + unit(Q - C) * (basis(Q) @ c)[:, None]) * m
        project(m); s.slide(ss(.9, 1, mm), lambda: project((m > .95) * 1.), 90)

    def slide(s, w, project, it):
        """Slide vertices along the surface until edges match their atlas length again (unfolds old relief walls, so texels are not stretched)."""
        a, b = s.E.T; key = lambda i, j: np.minimum(i, j) * s.n + np.maximum(i, j); uv = s.g.UV[s.g.F]; ek, el = np.concatenate([key(s.W[:, i], s.W[:, (i + 1) % 3]) for i in range(3)]), np.concatenate([np.linalg.norm(uv[:, i] - uv[:, (i + 1) % 3], axis=1) for i in range(3)])
        o = np.argsort(ek); u_, st = np.unique(ek[o], return_index=True); rest = np.maximum.reduceat(el[o], st) * 2048 * .000636; rest = rest[np.searchsorted(u_, key(a, b))]; deg = np.bincount(np.r_[a, b], minlength=s.n)
        atl = uv * 2048 * .000636; hu = abs((atl[:, 1, 0] - atl[:, 0, 0]) * (atl[:, 2, 1] - atl[:, 0, 1]) - (atl[:, 1, 1] - atl[:, 0, 1]) * (atl[:, 2, 0] - atl[:, 0, 0]))
        def squash():                                                        # triangles much taller in space than in the atlas: push the apex back towards the long side
            T = s.U[s.W]; le = np.linalg.norm(T[:, [2, 0, 1]] - T[:, [1, 2, 0]], axis=2); k = le.argmax(1); i = np.arange(len(T)); h = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / np.maximum(le[i, k], 1e-6); want = np.maximum(hu / np.maximum(np.linalg.norm(atl[i, (k + 1) % 3] - atl[i, (k + 2) % 3], axis=1), 1e-6), 5e-5)
            A, B, C = T[i, k], T[i, (k + 1) % 3], T[i, (k + 2) % 3]; e = unit(C - B); d = (B + e * ((A - B) * e).sum(1, keepdims=True)) - A; bad = (h > 1.6 * want) & (h > 5e-4); f = d * (bad * np.clip(1 - 1.2 * want / np.maximum(h, 1e-6), 0, 1) * .5)[:, None]; dv = np.zeros((s.n, 3)); c = np.zeros(s.n) + 1e-9
            for v, m in ((s.W[i, k], 1.), (s.W[i, (k + 1) % 3], -.5), (s.W[i, (k + 2) % 3], -.5)): np.add.at(dv, v, f * m); np.add.at(c, v, bad * 1.)
            return dv / np.maximum(c, 1)[:, None], bad
        if w is None: l = np.linalg.norm(s.U[a] - s.U[b], axis=1); bad = (l > 2.2 * rest) & (l > .0008); w = np.zeros(s.n); w[s.E[bad].ravel()] = 1; sq = squash()[1]; w[s.W[sq].ravel()] = 1; print("stretched edges / faces", bad.sum(), sq.sum()); w = np.minimum(s.diffuse(w, 6) * 6, 1); w[s.U[:, 1] < .012] = 0
        for _ in range(it):
            e = s.U[b] - s.U[a]; l = np.linalg.norm(e, axis=1); q = e * (np.clip((l - .85 * rest) / np.maximum(l, 1e-5), -1, 1) * .5 + .04)[:, None]; dv = np.zeros((s.n, 3)); np.add.at(dv, a, q); np.add.at(dv, b, -q); dv = (dv / deg[:, None] + squash()[0]) * w[:, None]
            if project: s.U += dv; project()
            else: s.U += dv - s.N * (dv * s.N).sum(1, keepdims=True)
        l = np.linalg.norm(s.U[a] - s.U[b], axis=1); print("  now", ((l > 2.2 * rest) & (l > .0008)).sum(), squash()[1].sum())

    def vnorm(s):
        t = s.U[s.W]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n = np.zeros((s.n, 3))
        for k in range(3): np.add.at(n, s.W[:, k], fn)
        return unit(n)

    def diffuse(s, v, it):
        if not hasattr(s, "M"): a, b = s.E.T; A = sp.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (s.n, s.n)).tocsr(); s.M = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for _ in range(it): v = .5 * v + .5 * (s.M @ v)
        return v

    def comp(s, sel, seed):
        a, b = s.E.T; m = sel[a] & sel[b]; l = connected_components(sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (s.n, s.n)), False)[1]
        return (l == l[np.where(sel, np.linalg.norm(s.U - seed, axis=1), 9).argmin()]) & sel

    # ---- fields ------------------------------------------------------------------------------------------------
    def lens(s, p):
        """Signed distance (+ inside) to the lens outline, measured on the unrolled front of the head; both eyes share one mirrored outline."""
        t = np.linspace(0, np.pi * .75, 400); e = np.stack([.0545 * np.sin(t), .068 * np.cos(t)], 1); L = np.r_[0, np.cumsum(np.hypot(*np.diff(e, axis=0).T))]
        a = np.arctan2(abs(p[:, 0] - X0) / .0545, (p[:, 2] - .038) / .068); arc = np.interp(a, t, L)
        top = spline([(48.6, 1082), (37, 1073.5), (26, 1066.5), (18.5, 1059.5), (13, 1051.5), (9.6, 1044.5), (8.6, 1040.5), (10.6, 1035.6), (15, 1030.4), (21, 1026.2), (27.5, 1024.4), (34.5, 1026.6), (40.5, 1033.6), (45.2, 1045), (47.8, 1062), (48.6, 1082)]) / 1000
        P = top[:-1].copy(); P[:, 0] = np.interp(np.arcsin(np.clip(P[:, 0] / .0545, 0, 1)), t, L); q = np.stack([arc, p[:, 1]], 1); o = np.full(len(p), -1.); k = (arc < .11) & (p[:, 1] > .99) & (p[:, 1] < 1.12); o[k] = sd_poly(q[k], P); return o, arc

    def tex(s, v): return (v[s.vi] * s.bc).sum(1) if v.ndim == 1 else (v[s.vi] * s.bc[..., None]).sum(1)

    def limbs(s):
        """Arm and leg axes from slice centroids of the separated limbs."""
        U = s.U; s.arm, s.leg = {}, {}; tri = U[s.W]; fa = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1); fc = tri.mean(1); s.part = np.zeros(s.n, int)
        def slices(sel, ys, w=.006):
            f = sel[s.W].all(1); o = []
            for y in ys: k = f & (abs(fc[:, 1] - y) < w); q = fc[k]; o.append([(q[:, 0].min() + q[:, 0].max()) / 2, y, (q[:, 2].min() + q[:, 2].max()) / 2] if k.any() else [np.nan] * 3)
            return np.array(o)
        for sg, h in ((1, (.158, .62, .062)), (-1, (-.160, .62, -.084))):
            c = s.comp((U[:, 1] < .835) & (U[:, 0] * sg > .06) & (U[:, 1] > .45), h); ys = np.r_[np.arange(.825, .50, -.01)]; C = slices(c, ys)
            up = C[0] + (C[0] - C[4]) * np.array([[2.2], [1.1]]) * [.9, 1, .8]; C = np.vstack([up, C]); y = C[:, 1]
            f = np.stack([np.interp(y, TORSO.ys, TORSO.cx), y, np.interp(y, TORSO.ys, TORSO.cz)], 1); r = unit((f - C) * [1, 0, 1]); a = np.interp(y, TORSO.ys, TORSO.yaw); fr = np.stack([-np.sin(a), 0 * a, np.cos(a)], 1)
            s.arm[sg] = Limb(C, unit(r + {1: .75, -1: .38}[sg] * fr)); s.part[c] = 1 if sg > 0 else 2
        for sg, h in ((1, (.09, .3, .02)), (-1, (-.07, .3, -.07))):
            c = s.comp(U[:, 1] < .537, h); s.part[c & (U[:, 1] < .537)] = 3 if sg > 0 else 4; C = slices(c, np.arange(.53, .055, -.01)); hd = np.interp(C[:, 1], [.05, .10, .30, .45, .54], {1: [-2, -4, -6, -6, -8], -1: [-60, -52, -38, -26, -20]}[sg])
            f = np.radians(hd); fr = np.stack([np.sin(f), 0 * f, np.cos(f)], 1); inn = np.stack([-sg * np.cos(f), 0 * f, sg * np.sin(f)], 1); a = np.radians({1: 40, -1: 8}[sg])      # turn the stripe a little to the front so it reads from there
            q = U[c & (U[:, 1] < .03)]; toe = q[np.argmax(q @ fr[-1])]; foot = [C[-1] + [0, -.012, 0] + fr[-1] * .004, C[-1] * [1, 0, 1] + [0, .030, 0] + fr[-1] * .022, C[-1] * [1, 0, 1] + [0, .017, 0] + fr[-1] * .055, toe * [1, 0, 1] + [0, .010, 0], toe * [1, 0, 1] + [0, .008, 0] + fr[-1] * .03]
            C2 = np.vstack([C, foot]); ref = unit(inn * np.cos(a) + fr * np.sin(a)); s.leg[sg] = Limb(C2, np.vstack([ref, np.repeat(inn[-1:], 5, 0)])); s.leg[sg].fr = fr[-1]; s.leg[sg].ankle = C[-1]
            s.seam_y = Y = np.arange(0, .56, .002); a = np.radians({1: 40, -1: 8}[sg]) * ss(.05, .26, Y)[:, None]; flat = lambda A: gaussian_filter1d(np.stack([np.interp(Y, C[::-1, 1], A[::-1, i]) for i in range(3)], 1), 16, axis=0, mode="nearest"); i_, f_ = flat(inn), flat(fr); s.seam = getattr(s, "seam", {}); s.seam[sg] = (flat(C) - .004 * f_ * ss(.07, .03, Y)[:, None], unit(i_ * np.cos(a) + f_ * np.sin(a)))      # smooth centre line and facing of the inner stripe

    def split(s):
        """Assign every vertex to torso(0) / arm / leg / head by growing up the armpit crease from the separated limbs."""
        d = {sg: s.arm[sg](s.U, 1)[2] for sg in (1, -1)}; x, y, z = s.U.T; lx, lz = TORSO(s.U); nx = TORSO(s.U + s.N * .001)[0] - lx; nx = s.diffuse(nx / .001, 2)
        for sg in (1, -1):
            r = np.interp(y, [.80, .84, .88, .93], [.030, .031, .036, .040]); s.part[(y >= .83) & (y < .93) & (lx * sg > np.where(lz > 0, .068, .093)) & ((nx * sg < -.1) | (lx * sg > np.where(lz > 0, .096, .106)) | ((nx * sg < .12) & (lx * sg > .087) & (lz > 0)) | ((s.N[:, 1] < -.25) & (lx * sg > .078))) & (d[sg] < r + np.where(lz > 0, .018, .006)) & (s.part == 0)] = 1 if sg > 0 else 2
        for sg in (1, -1):                                                   # skin that faces the arm bone instead of pointing away from it is chest wall
            A = s.arm[sg]; c = A.C[cKDTree(A.C).query(s.U)[1]]; o = (unit(s.U - c) * unit(s.diffuse(s.N, 3))).sum(1); s.part[(s.part == (1 if sg > 0 else 2)) & (y > .825) & (y < .885) & (o < .1)] = 0
        k = (y > .82) & (y < .94); s.part[k] = np.stack([s.diffuse((s.part == i) * 1., 3) for i in range(5)], 1).argmax(1)[k]

    def raster(s):
        g = s.g; m = (s._raster or (lambda g, r: g.raster(r)))(g, RES); hit = np.zeros(len(g.F), bool); hit[m["fid"][m["mask"]]] = True; k = np.nonzero(~hit)[0]                # sub-texel faces get their centroid texel
        c = np.clip((g.UV[g.F[k]].mean(1) * RES - .5).round().astype(int), 0, RES - 1); q = ~m["mask"][c[:, 1], c[:, 0]]; k, c = k[q], c[q]
        m["mask"][c[:, 1], c[:, 0]] = True; m["fid"][c[:, 1], c[:, 0]] = k; m["pos"][c[:, 1], c[:, 0]] = g.P[g.F[k]].mean(1); m["nrm"][c[:, 1], c[:, 0]] = unit(g.N[g.F[k]].mean(1)); s.mask = m["mask"]; s.p, s.nr = m["pos"][s.mask].astype(float), m["nrm"][s.mask].astype(float)
        s.fid = m["fid"][s.mask]; s.vi = s.W[s.fid]; A, B, C = (s.U[s.vi[:, k]] for k in range(3)); e1, e2, d = B - A, C - A, s.p - A
        a, b, c, u, v = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1), (d * e1).sum(1), (d * e2).sum(1); q = a * c - b * b + 1e-30
        y, z = (c * u - b * v) / q, (a * v - b * u) / q; s.bc = np.clip(np.stack([1 - y - z, y, z], 1), 0, 1)

    # ---- webs --------------------------------------------------------------------------------------------------
    def lines(s, f, k, wrap=None):
        """Distance (m) to the integer iso-lines of fields f(p) -> (n, m), using the surface gradient so widths stay constant."""
        p, n = s.p[k], s.nr[k]; t1 = unit(np.cross(n, np.where(abs(n[:, :1]) > .8, [[0, 1., 0]], [[1., 0, 0]]))); t2 = np.cross(n, t1); e = 1e-4
        F = f(p); D = [f(p + t * e) - F for t in (t1, t2)]
        if wrap is not None: D = [d - wrap * np.round(d / wrap) for d in D]
        G = np.sqrt((D[0] / e) ** 2 + (D[1] / e) ** 2); return F, abs(F - np.round(F)) / np.maximum(G, 1e-6), G

    @staticmethod
    def sag(f): f = f - np.floor(f); return 1 - (2 * f - 1) ** 2

    def head_field(s, p):
        """Spokes through the nose bridge and rings around it; the far pole hides below the jaw line."""
        B, Q = np.array([X0, 1.0395, .106]), np.array([X0, .925, -.045]); C = (B + Q) / 2 + [0, .012, 0]; a = unit(B - C); up = unit(np.array([0, 1., 0]) - a * a[1]); r = np.cross(up, a); d = p - C
        A = np.arctan2(d @ r, d @ up); rho = np.degrees(np.arctan2(np.hypot(d @ r, d @ up), d @ a)); S = A / (2 * np.pi) * 12; ring = np.interp(rho, [0, 7.5, 28, 50, 72, 94, 115, 135, 155, 180], np.arange(10)); return np.stack([S, ring + .20 * s.sag(S) * ss(12, 40, rho)], 1)

    def jaw(s, p): return p[:, 1] - np.interp(p[:, 2], [-.04, .0, .04, .075, .11], [.985, .984, .982, .980, .974])                                        # head above, neck below

    def harmonic(s):
        """Neck-to-hip potential, relabelled with the height of its front centre line: rings that wrap shoulders and back evenly."""
        y = s.U[:, 1]; lo, hi = .60, .985; dom = (s.part == 0) & (y > lo) & (s.jaw(s.U) < 0); a, b = s.E.T; w = 1 / np.maximum(np.linalg.norm(s.U[a] - s.U[b], axis=1), 2e-4); q = dom | (s.part == 0); m = q[a] & q[b]
        A = sp.coo_matrix((np.r_[w[m], w[m]], (np.r_[a[m], b[m]], np.r_[b[m], a[m]])), (s.n, s.n)).tocsr(); L = sp.diags(np.asarray(A.sum(1)).ravel() + 1e-12) - A; h = np.where(y > .8, 1., 0.); i = np.nonzero(dom)[0]; j = np.nonzero(~dom)[0]; L = L.tocsr()
        h[i] = splu(L[i][:, i].tocsc()).solve(-L[i][:, j] @ h[j]); lx, lz = TORSO(s.U); c = dom & (abs(lx) < .010) & (lz > 0); o = np.argsort(y[c]); yy, hh = y[c][o], gaussian_filter1d(h[c][o], 8); hh = np.maximum.accumulate(hh) + np.arange(len(hh)) * 1e-9
        k = dom & (y > .83); q = np.interp(h[k], hh, yy); P, V = s.U[k], q; P = np.vstack([P, *[P[(y[k] < .87)]] * 1]); V = np.r_[V, y[k][y[k] < .87]]                     # smooth polynomial fit: no mesh noise in the rings
        A = s.poly(P); s.vc = np.linalg.solve(A.T @ A + 1e-4 * np.eye(A.shape[1]) * len(A), A.T @ V)

    def poly(s, p):
        lx, lz = TORSO(p); a, b, c = lx / .1, lz / .08, (p[:, 1] - .91) / .08; a2 = a * a; return np.stack([a2 ** i * b ** j * c ** k for i in range(4) for j in range(6) for k in range(6) if 2 * i + j + k <= 6], 1)

    def v(s, p): y = p[:, 1]; w = ss(.850, .905, y); o = y.copy(); k = w > 0; o[k] = y[k] * (1 - w[k]) + (s.poly(p[k]) @ s.vc) * w[k]; return o

    def belt(s, A):
        return np.interp(abs(A), [0, 22, 45, 70, 100, 135, 160, 180], [.636, .648, .664, .680, .688, .682, .674, .670])

    def webs(s):
        """Returns line mask over all texels. Region borders are themselves web lines, so nothing ends in mid-air."""
        N = len(s.p); d = np.full(N, 9.); y = s.p[:, 1]; part = s.tp; put = lambda k, *q: d.__setitem__(k, np.minimum.reduce([d[k], *q]))
        jaw = s.jaw(s.p); hd = np.nonzero((part == 0) & (jaw > -.002) & (y > .95))[0]; F, D, G = s.lines(s.head_field, hd, np.array([12, 99])); o = jaw[hd] > 0; put(hd[o], np.where(F[o, 1] > 1, D[o, 0], 9), np.where((F[o, 1] > .5) & ((np.round(F[o, 1]) < 8) | (s.p[hd[o], 2] > .02)), D[o, 1], 9))
        tk = np.nonzero((part == 0) & (y > .60) & (jaw < .003))[0]; vt = s.v(s.p[tk])
        rings = np.array([.60, .6515, .667, .684, .704, .728, .757, .792, .830, .866, .898, .922, .940, .957, .973, .989])
        def torso(p):
            lx, lz = TORSO(p); A = np.degrees(np.arctan2(lx, lz)); S = A / 22.5; v = s.v(p); L = s.belt(A); q = v - (L - .636) * ss(.83, .70, v)
            sp_ = np.interp(v, rings[1:-1], np.diff(rings)[1:]); w = np.interp(q, rings, np.arange(len(rings))); return np.stack([S, w - .26 * s.sag(S), (q - .636) * 100, (q - .684) * 100], 1)
        F, D, G = s.lines(torso, tk, np.array([16, 99, 99, 99])); S = F[:, 0]; q = F[:, 2] / 100 + .636; v = vt; back = abs(S) > 4; sb = np.where(back, 8 - abs(S), abs(S)); lim = 2.
        panel = sb < lim; belt = (q > .636) & (q < .684); hip = q > .636; upper = v > np.where(back | (abs(S) > 2.6), .900, .842); on = hip & (panel | belt | upper)
        near = hip & (jaw[tk] < 0) & (abs(sb - lim) < .5); put(tk[near], np.where(abs(np.round(S[near])) == np.where(back[near], 6, 2), D[near, 0], 9))
        on &= jaw[tk] < 0; put(tk[on], D[on, 0], np.where((F[on, 1] > 1.2) & (F[on, 1] < 14.5), D[on, 1], 9)); put(tk, abs(q - .636) / np.maximum(G[:, 2] / 100, .3)); o = ~panel & (q > .66) & (q < .70); put(tk[o], abs(q[o] - .684) / np.maximum(G[o, 3] / 100, .3))
        put(tk[abs(jaw[tk]) < .003], abs(jaw[tk])[abs(jaw[tk]) < .003] )
        for sg in (1, -1):
            k = np.nonzero(part == (1 if sg > 0 else 2))[0]; A_ = s.arm[sg]; tr = np.array([0, .022, .052, .082, .112, .140, .166, .190, .212, .232, .250, .267, .283, .298, .312, .326, .342, .36, .40])
            def arm(p): t, a, r = A_(p, -sg); S = a / 360 * 7; return np.stack([S, np.interp(t, tr, np.arange(len(tr))) + .24 * s.sag(S)], 1)
            F, D, G = s.lines(arm, k, np.array([7, 99])); s.armc[sg] = (k, F); put(k, np.where((np.round(F[:, 0]) == 1) & (F[:, 1] > 17), 9, D[:, 0]), D[:, 1])      # no strand through the hollow of the fist
        for sg in (1, -1):
            k = np.nonzero(part == (3 if sg > 0 else 4))[0]; A_ = s.leg[sg]; tr = np.r_[0, np.array([.306, .330, .356, .380, .402, .422, .440, .456, .472, .488, .505, .522, .540, .558, .577, .60, .7])]
            def leg(p): t, a, r = A_(p, sg); S = a / 360 * 8 + .5; return np.stack([S, np.interp(t, tr, np.arange(len(tr))) + .24 * s.sag(S)], 1)
            F, D, G = s.lines(leg, k, np.array([8, 99])); put(k, np.where(F[:, 1] > 2, D[:, 0], 9), np.where(F[:, 1] > 1.5, D[:, 1], 9)); s.legc[sg] = (k, F)
        return d

    # ---- red graphics ------------------------------------------------------------------------------------------
    def spray(s, sd, k=1., g_=.0):
        """Painted edge: solid body with a crisp, slightly wavering border (k = waver); g_ adds fine overspray specks."""
        e = sd + k * (.00045 * s.n5 + .00020 * s.n2); m = ss(-1.5 * s.aa, 1.5 * s.aa, e); g = ss(.55, .75, s.n1 + .55 * s.n2 - .62 * np.clip(-e / .0025, 0, 3) + .15); return np.maximum(m, g * ss(-.003, -.0006, e) * g_)

    def emblem(s, drips=True):
        """Spider in a broken ring: strokes (x, y, radius) in reference pixels around the body centre, smooth-unioned into an SDF grid (0.2 mm)."""
        R = []; add = lambda V, n=10: R.append(spline(V, n))
        for q in (-1, 1):
            add([(q * 58, 108, 4.6), (q * 56, 96, 6.6), (q * 54, 78, 6.4), (q * 58, 58, 6.2), (q * 66, 38, 6.4)])                      # claw that hooks into the ring
            add([(q * 16, 17, 7), (q * 38, 32, 5.4), (q * 62, 54, 5.6), (q * 82, 77, 6.6), (q * 92, 89, 4.4)])                       # long upper leg, crosses the claw
            add([(q * 20, 5, 6), (q * 44, 11, 4.6), (q * 70, 22, 5)]); add([(q * 20, -7, 6), (q * 48, -8, 4.6), (q * 74, -8, 5)])
            add([(q * 17, -14, 8), (q * 33, -31, 6.4), (q * 39, -58, 6.0), (q * 37, -100, 6.4), (q * 36, -124, 7.6), (q * 36, -138, 7)]); add([(q * 6, 28, 7), (q * 9.5, 44, 4)], 6)   # lower leg runs out in a drip
        add([(0, 20, 18), (0, 4, 30), (0, -14, 27), (0, -26, 19)])
        th = np.radians(np.linspace(116, -212, 160)); w = np.interp(np.degrees(th), [-212, -200, -165, -130, -90, -50, -15, 15, 45, 75, 104, 116], [6, 7.6, 8.6, 6.8, 5.2, 6.8, 11, 10, 7.6, 7, 5.8, 1.5]); R.append(np.stack([79 * np.cos(th), -12 + 92 * np.sin(th), w], 1))
        for x, y, r in ((-16, -54, 2.0), (-8, -63, 2.2), (0, -56, 2.0), (8, -86, 1.9), (16, -55, 2.0)) if drips else (): R.append(np.array([(x, -30, 5.0), (x, -42, 3.4), (x, y + 6, r), (x, y, r + .5)], float))     # evenly spaced drips, one long
        g = np.arange(-160, 161, .4); X, Y = np.meshgrid(g, g); acc = np.zeros(X.shape); K = 1.5; best = np.full(X.shape, -999.)
        for V in R:
            f = np.full(X.shape, -999.)
            for a, b in zip(V, V[1:]):
                e = b[:2] - a[:2]; m = .5 * (a + b); L = np.hypot(*e) + 60; i0, i1, j0, j1 = [int(np.clip((v + 160) / .4, 0, len(g))) for v in (m[1] - L, m[1] + L, m[0] - L, m[0] + L)]; x, y = X[i0:i1, j0:j1] - a[0], Y[i0:i1, j0:j1] - a[1]
                t = np.clip((x * e[0] + y * e[1]) / (e @ e + 1e-9), 0, 1); f[i0:i1, j0:j1] = np.maximum(f[i0:i1, j0:j1], a[2] + (b[2] - a[2]) * t - np.hypot(x - t * e[0], y - t * e[1]))
            acc += np.exp(np.clip(f / K, -40, 40)); best = np.maximum(best, f)
        return np.where(best > -30, K * np.log(np.maximum(acc, 1e-17)), -40.)

    def stamp(s, E, u, v, scale):
        c = np.stack([(v / scale + 160) / .4, (u / scale + 160) / .4]); return map_coordinates(E, c, order=1, cval=-40.) * scale

    def reds(s):
        p = s.p; x, y, z = p.T; lx, lz = TORSO(p); part = s.tp; N = len(p); out = {}; u = abs(lx)
        front = np.array(list(spline([(.092, .985), (.088, .955), (.0545, .829)])) + list(spline([(.0545, .829), (.074, .858), (.092, .873)])) + [(.20, .873), (.20, .985)])
        back = np.array(list(spline([(.092, .985), (.088, .957), (.048, .934), (0, .923), (-.03, .926)])) + list(spline([(-.03, .8925), (0, .893), (.040, .891), (.075, .880), (.108, .860)])) + [(.20, .860), (.20, .985)])
        k = (y > .80) & (y < .99) & (part == 0); q = np.stack([u, y], 1)[k]; w = ss(-.010, .010, lz[k]); sd = np.full(N, -.05); sd[k] = sd_poly(q, front) * w + sd_poly(q, back) * (1 - w); k = (part == 1) | (part == 2); sd[k] = y[k] - .843      # sleeve: level all round the arm
        out["shoulder"] = s.spray(sd, .3)
        E = s.emblem(); S = .00059; e = s.stamp(E, lx, y - .858, S); out["chest"] = s.spray(np.where((lz > .015) & (part == 0), e, -.05), .55); e = s.stamp(E, -lx, y - .810, S * .97); out["back"] = s.spray(np.where((lz < -.01) & (part == 0), e, -.05), .55)
        # inner arm stripes flow into the red hands
        st = np.full(N, -.05); hand = np.full(N, -.05)
        for sg in (1, -1):
            k = np.nonzero((part == (1 if sg > 0 else 2)))[0]; t, a, r = s.arm[sg](p[k], -sg); hw = soft(t, [0, .03, .10, .16, .24, .30, .325, .345], [44, 43, 37, 33, 32, 36, 52, 80], .010); st[k] = np.radians(hw - abs(a)) * np.maximum(r, .008)
            hy = {1: .548, -1: .552}[sg] + .010 * np.cos(np.radians(a)); hand[k] = hy - y[k]
        for sg in (1, -1):
            k = np.nonzero((part == (3 if sg > 0 else 4)))[0]; c, ref = s.seam[sg]; Y = y[k]; at = lambda A: np.stack([np.interp(Y, s.seam_y, A[:, i]) for i in (0, 2)], 1); q = p[k][:, [0, 2]] - at(c); m = unit(at(ref)); f = q[:, 0] * m[:, 1] - q[:, 1] * m[:, 0]
            w = soft(Y, [.0, .0125, .030, .055, .10, .20, .32, .42, .455, .49, .525, .54], [.022, .0185, .0125, .0100, .0100, .0118, .0145, .0165, .0160, .0100, 0, -.004], .006); st[k] = np.where((q * m).sum(1) > 0, w - abs(f), -.02)      # constant-width band seen from the inner side
        out["stripe"] = s.spray(st, .3); out["hand"] = s.spray(hand, .4)
        so = np.full(N, -.05)
        for sg in (1, -1): k = np.nonzero((part == (3 if sg > 0 else 4)) & (y < .05))[0]; so[k] = .0125 - y[k]
        out["sole"] = s.spray(so, .4); s.sd = dict(stripe=st, hand=hand, sole=so); return out

    # ---- fabric ------------------------------------------------------------------------------------------------
    def knit(s):
        """Fine chevron knit (0..1 thread height) following torso, limbs and head; fades where it would alias."""
        N = len(s.p); K = np.zeros((N, 2)); part = s.tp; rows = .0030
        def pat(f, k, wrap):
            p, n = s.p[k], s.nr[k]; t1 = unit(np.cross(n, np.where(abs(n[:, :1]) > .8, [[0, 1., 0]], [[1., 0, 0]]))); t2 = np.cross(n, t1); F = f(p); g = []
            for t in (t1, t2): D = f(p + t * 1e-4) - F; D[:, 0] -= wrap * np.round(D[:, 0] / wrap); g.append(D / 1e-4)
            G = np.sqrt(g[0] ** 2 + g[1] ** 2); a = F[:, 0]; m = abs(a - np.floor(a) - .5) * 2; h = F[:, 1] + m * .55; th = ss(.95, .35, abs(h - np.floor(h) - .5) * 2) * ss(.02, .25, m) * ss(1., .85, m); return np.stack([th, np.ones(len(k))], 1) * (ss(620, 430, G[:, 0]) * ss(620, 430, G[:, 1]) * ss(60, 160, G[:, 0]) * ss(60, 160, G[:, 1]))[:, None]
        def tor(p): lx, lz = TORSO(p); return np.stack([np.arctan2(lx, lz) / (2 * np.pi) * 128, p[:, 1] / rows], 1)
        k = np.nonzero(((part == 0) & (s.p[:, 1] < .985)) | ((part > 2) & (s.p[:, 1] > .5)))[0]; K[k] = pat(tor, k, 128)
        k = np.nonzero((part == 0) & (s.p[:, 1] >= .985))[0]; K[k] = pat(lambda p: np.stack([np.arctan2(p[:, 0] - X0, p[:, 2] - .04) / (2 * np.pi) * 112, p[:, 1] / rows], 1), k, 112)
        for sg in (1, -1):
            for L, i, fr, n in ((s.arm[sg], 1 if sg > 0 else 2, -sg, 48), (s.leg[sg], 3 if sg > 0 else 4, sg, 72)): k = np.nonzero(part == i)[0]; w = ss(.505, .530, s.p[k, 1:2]) * (i > 2); q = w[:, 0] < 1; K[k] = K[k] * w; k, w = k[q], w[q]; K[k] += (1 - w) * pat(lambda p: (lambda t, a, r: np.stack([a / 360 * n, t / rows], 1))(*L(p, fr)), k, n)
        for f in (lambda p: np.stack([TORSO(p)[1] / .0049, p[:, 1] / rows], 1), lambda p: np.stack([TORSO(p)[1] / .0049, TORSO(p)[0] / rows], 1)): q = np.nonzero((part < 3) & (s.p[:, 1] > .80) & (s.p[:, 1] < .985) & (K[:, 1] < .98))[0]; K[q] += (1 - K[q, 1:]) * pat(f, q, 1e6)      # shoulder sides and tops
        return K[:, 0] + .45 * (1 - K[:, 1]), K[:, 0]                       # tone (neutral where the pattern fades) and relief

    # ---- compose -----------------------------------------------------------------------------------------------
    def paint(s):
        s.limbs(); s.split(); s.harmonic(); s.raster(); p = s.p; x, y, z = p.T; N = len(p); s.armc, s.legc = {}, {}
        I = np.stack([s.tex(s.diffuse((s.part == i) * 1., 2)) for i in range(5)], 1); s.tp = I.argmax(1)
        for sg, xc in ((1, [.0955, .097, .1006, .107, .113]), (-1, [.075, .0735, .0737, .074, .076])): s.tp[(s.tp == (1 if sg > 0 else 2)) & (y > .83) & (y < .878) & (x * sg < np.interp(y, [.84, .848, .858, .867, .875], xc)) & (s.nr[:, 2] < .35) & (s.nr[:, 0] * sg > -.25)] = 0      # back wall inboard of the armpit crease
        s.n5, s.n2, s.n1 = noise(p, .006, 1), noise(p, .0017, 2), noise(p, .00075, 3)
        P, q = s.U[s.W], s.g.UV[s.g.F].astype(float) * RES; E1, E2, a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; D = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; D = np.where(abs(D) < 1e-6, 1e-6, D)[:, None]
        fp = np.linalg.norm(np.stack([(E1 * b[:, 1:] - E2 * a[:, 1:]) / D, (E2 * a[:, :1] - E1 * b[:, :1]) / D], 1), axis=(1, 2)); s.aa = np.clip(.5 * fp[s.fid], .00018, .0008)          # half a texel in metres: edges soften instead of combing where the atlas is coarse
        d = s.webs(); wl = ss(.00054 + s.aa, .00054 - s.aa, d); R = s.reds(); sd, arc = s.lens(p); fr = (z > .02) & (y > 1.0); sd = np.where(fr, sd, -1); rimw = .0044
        rim = ss(-rimw - s.aa, -rimw + s.aa, sd); lens = ss(-s.aa, s.aa, sd); wl = wl * (1 - rim); 
        red = np.maximum.reduce(list(R.values())); graf = np.maximum(R["chest"], R["back"]); K, Kh = (v * (1 - rim) for v in s.knit())
        al = np.tile(SUIT, (N, 1)); mix = lambda A, m, c: A + (np.asarray(c, float) - A) * (m[:, None] if np.ndim(A) > 1 else m)
        al = mix(al, K * .75, KNIT); al = mix(al, wl, WEB); al = mix(al, red, RED); al = al * (1 - .07 * red * (1 - K) )[:, None]
        hw = wl * ss(-.0005, .009, s.sd["hand"]); al = mix(al, hw * .9, INK); cr = s.crease() * R["hand"]; al = mix(al, cr * .85, INK)
        ro = np.full(N, .50) - .06 * K; ro = mix(ro, wl, .40); ro = mix(ro, red, .46); h = Kh * .000045 * (1 - .4 * red) + wl * .00010 * (1 - red) - hw * .00012
        al = mix(al, rim, RED); ro = mix(ro, rim, .34)
        c = [(0, 246, 240, 240), (.014, 250, 246, 238), (.026, 226, 246, 238), (.036, 222, 236, 250), (.047, 240, 228, 250), (.058, 252, 240, 244), (.075, 236, 244, 252)]; c = np.array(c, float); q = arc + .10 * (y - 1.05); L = np.stack([np.interp(q, c[:, 0], gaussian_filter1d(c[:, k], .01)) for k in (1, 2, 3)], 1); L = 238 + (L - 238) * 1.15 - 4
        al = mix(al, lens, L); ro = mix(ro, lens, .16); h += .0004 * ss(-rimw - .0006, -rimw + .0006, sd) - .00048 * ss(-.0008, .0008, sd); em = lens[:, None] * L * .10; s.masks = dict(R=R, wl=wl, K=K); s.put(al, ro, h, em)

    def crease(s):
        """Soft dark line in the finger creases (concave edges of the fist)."""
        H = (s.lap(s.U) @ s.U * s.N).sum(1); H = s.diffuse(H, 1); hand = (s.U[:, 1] < .53) & (abs(s.U[:, 0]) > .11) & (s.U[:, 1] > .45); a, b = np.percentile(H[hand], [89, 97]); print('crease', a, b); return s.tex(ss(a, b, H) * hand)

    def put(s, al, ro, h, em):
        g, m = s.g, s.mask; n = len(g.P); F = g.F; e = np.vstack([F[:, :2], F[:, 1:]]); fi = connected_components(sp.coo_matrix((np.ones(len(e)), e.T), (n, n)), False)[1][F[:, 0]]; I = np.full(m.shape, -1); I[m] = fi[s.fid]
        full = lambda v: grow(g.dilate(np.stack([s.grid(v[:, k]) for k in range(v.shape[1])], -1), m)); half = lambda a: a.reshape(RES // 2, 2, RES // 2, 2, 3).mean((1, 3))
        t = s.U[s.W]; a3 = np.bincount(fi, np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2); q = g.UV[F] * RES; ext = np.zeros(len(a3)); np.maximum.at(ext, fi, (q.max(1) - q.min(1)).max(1)); au = np.bincount(fi, abs((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])) / 2)
        thin = (a3 > 3e-7) & (au / np.maximum(ext, 1) < 3.5) & (ext < 80); S = np.isin(I, np.nonzero(thin)[0]); from_ = distance_transform_edt(~S, return_indices=True); ring = (from_[0] > 0) & (from_[0] < 1.5); src = from_[1][:, ring]; print("thin atlas slivers", thin.sum())
        def grow(A): A = A.copy(); A[ring] = A[src[0], src[1]]; return A       # one-texel margin around hairline islands so filtering does not pick up their neighbours
        g.set_image("albedo", full(al).clip(0, 255).round()); g.set_image("emissive", half(full(em)).clip(0, 255).round())
        o = s.ao0; g.set_image("orm", half(full(np.stack([s.tex(o) * 255, ro * 255, ro * 0], 1))).clip(0, 255).round())
        H = s.grid(h) / TEXEL
        def grad(ax):                                                       # one-sided at island borders: neighbouring islands never leak into the relief
            d = np.diff(H, axis=ax); ok = np.diff(I, axis=ax) == 0; pad = lambda v, a: np.pad(v, [(a, 1 - a) if q == ax else (0, 0) for q in (0, 1)]); num = pad(d * ok, 0) + pad(d * ok, 1); return num / np.maximum(pad(ok * 1., 0) + pad(ok * 1., 1), 1)
        nn = unit(np.stack([-grad(1), grad(0), np.ones(m.shape)], -1)); g.set_image("normal", ((unit(half(grow(g.dilate(nn, m)))) * .5 + .5) * 255).round().clip(0, 255))

    def grid(s, v): o = np.zeros(s.mask.shape); o[s.mask] = v; return o

    def ao(s):
        """Old baked occlusion, averaged onto vertices and diffused: keeps the broad shading, drops the old relief."""
        o = s.g.image("orm")[..., 0].astype(float) / 255; r = len(o); c = np.clip((s.g.UV * r - .5).round().astype(int), 0, r - 1); v = o[c[:, 1], c[:, 0]]; w = np.bincount(s.g.weld, minlength=s.n); a = np.bincount(s.g.weld, v, s.n) / w
        a = s.diffuse(a, 24); s.ao0 = .45 + .55 * a


def main(src=None, dst=ROOT / "models/miles_morales.glb", raster=None):
    if src is None:
        src = Path(tempfile.mkdtemp()) / "base.glb"; src.write_bytes(subprocess.run(["git", "show", BASE], cwd=ROOT, check=True, capture_output=True).stdout)
    s = Painter(src, raster); s.ao(); s.geometry(); s.paint(); s.g.save(dst); print("wrote", dst); return s


if __name__ == "__main__": main(*sys.argv[1:3])
