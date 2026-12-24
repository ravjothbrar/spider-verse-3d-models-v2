#!/usr/bin/env python3
"""In-place refinement of models/iron_spider.glb: relief-free low-pass surface + analytic suit design (colour, metal, normal map).
Topology and UVs are untouched.   python3 pipeline/chars/iron_spider/refine.py [input.glb] [output.glb]
Default input is the committed GLB (git show bb14404:models/iron_spider.glb). Object space: metres, Y up, +Z front.
Every pattern is a function of a body-local chart (head frame, chest template, limb axis), evaluated at p, p+eT and p+eB, so the
normal map is the exact gradient of the painted relief and has no atlas seams."""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull, cKDTree
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "pipeline"))
from glbio import GLB, unit

BASE = "bb14404:models/iron_spider.glb"
RES = int(os.environ.get("RES", 4096))
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
A3 = lambda *v: np.array(v, float)
RED, NAVY, GOLD, WEB, DARK, WHITE = rgb("C01024"), rgb("1B2940"), rgb("DDBB78"), rgb("2A0A12"), rgb("0C0F16"), rgb("F4FAFF")
TIPS = dict(ul=1371, ur=35229, lr=35324, ll=210, rh=33384, lh=11)      # welded vertex ids: back-arm blade tips, finger tips
MECH = dict(ul=.862, ur=.790, lr=.800, ll=.755)                         # geodesic length of each back arm, tip to back plate

# chest/back chart: 3D landmark -> (dx, y) in the front-view reference layout, dx signed (character right < 0), y downwards
MARKS = np.array([(-.0781, .5683, .0671, 0, 457), (-.0845, .4969, .0458, 0, 635), (-.0915, .5459, .0569, -27, 520), (-.0716, .5475, .0771, 27, 520), (-.0975, .5122, .0384, -57, 600),
    (-.0687, .5115, .0784, 57, 600), (-.0984, .5753, .0456, -80, 462), (-.051, .5558, .095, 80, 462), (-.0876, .6137, .031, -90, 383), (-.0403, .5835, .0908, 90, 383),
    (-.0708, .6467, .0097, -150, 345), (.0089, .6081, .0905, 150, 345), (-.1025, .6301, .006, -205, 405), (.0045, .5845, .1134, 205, 405), (-.0648, .5882, .0683, 0, 405),
    (-.0514, .6096, .074, 0, 340), (-.0983, .5145, -.0451, -200, 600), (-.0215, .5095, .1064, 200, 600), (-.0961, .5889, -.0385, -215, 500), (-.0075, .533, .1146, 215, 520),
    (-.0825, .4692, .0394, 0, 705), (-.0814, .4405, .0366, 0, 770), (-.0791, .4194, .0343, 0, 820), (-.0747, .4006, .0317, 0, 882), (-.092, .4027, .0175, -60, 882), (-.0503, .3954, .0444, 60, 882),
    (-.0968, .4335, .0195, -57, 780), (-.0582, .4264, .0493, 57, 780), (-.1036, .4524, -.0427, -170, 760), (-.1022, .4187, -.0499, -165, 845), (-.0012, .4145, .0509, 165, 845),
    (-.0647, .3667, .0315, 0, 960), (-.1152, .368, -.014, -140, 960), (.0013, .362, .0527, 140, 960), (.0126, .592, -.0185, 0, 470), (.0075, .5033, -.0325, 0, 680), (-.0066, .6366, .0221, 0, 385),
    (-.0704, .5131, -.0705, -200, 600), (.0496, .5077, .0387, 200, 600), (-.0424, .6509, -.0149, -150, 345), (-.0637, .6512, -.0533, -205, 405), (-.0067, .4833, -.0438, 0, 740),
    (-.0047, .4149, -.0495, 0, 870), (.0102, .376, -.0596, 0, 960), (.0167, .4269, .0366, 170, 780), (-.0784, .4116, -.0718, -165, 845), (.0253, .4054, .0274, 165, 845),
    (.0285, .4159, -.0155, 100, 865), (-.0435, .4206, -.0675, -100, 860), (.0108, .4928, -.0296, 60, 740), (-.0087, .4925, -.0468, -50, 740)])


# ---- 2D shapes -----------------------------------------------------------------------------------------------------
def sdf(poly, x, y):
    """Signed distance to a closed polygon, negative inside."""
    P = np.asarray(poly, np.float32); d = np.full(x.shape, 1e9, np.float32); w = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(P, np.roll(P, -1, 0)):
        ex, ey = bx - ax, by - ay; px, py = x - ax, y - ay; t = np.clip((px * ex + py * ey) / (ex * ex + ey * ey + 1e-12), 0, 1)
        d = np.minimum(d, (px - t * ex) ** 2 + (py - t * ey) ** 2); c = (ay > y) != (by > y)
        if ay != by: w ^= c & (px < ex * py / ey)
    return np.where(w, -1, 1) * np.sqrt(d)

def seg(pts, x, y):
    d = np.full(x.shape, 1e9, np.float32)
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        ex, ey = bx - ax, by - ay; px, py = x - ax, y - ay; t = np.clip((px * ex + py * ey) / (ex * ex + ey * ey), 0, 1); d = np.minimum(d, (px - t * ex) ** 2 + (py - t * ey) ** 2)
    return np.sqrt(d)

def band(pts, hw):
    """Mitred outline of a polyline with per-node half widths."""
    P = np.asarray(pts, float); w = np.broadcast_to(np.asarray(hw, float), len(P)); d = unit(np.diff(P, axis=0)); n = np.stack([-d[:, 1], d[:, 0]], 1)
    m = np.vstack([n[:1], unit(n[:-1] + n[1:]), n[-1:]]); k = np.r_[1, np.maximum((m[1:-1] * n[1:]).sum(1), .35), 1]; o = m * (w / k)[:, None]
    return np.vstack([P + o, (P - o)[::-1]])

def grow(poly, r):
    """Mitred outward offset of a polygon."""
    P = np.asarray(poly, float); q = np.roll(P, -1, 0); P = P[np.linalg.norm(q - P, axis=1) > 1e-6]
    if (P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1)).sum() < 0: P = P[::-1]
    d = unit(np.roll(P, -1, 0) - P); n = np.stack([d[:, 1], -d[:, 0]], 1); a = np.roll(n, 1, 0); m = unit(a + n); return P + m * (r / np.maximum((m * n).sum(1), .4))[:, None]

def curve(P, sharp=(), k=12):
    """Closed Catmull-Rom outline with chosen corners kept sharp."""
    P = np.asarray(P, float); n = len(P); out = []
    for i in range(n):
        a, b, c, d = (P[(i + j) % n] for j in (-1, 0, 1, 2)); t1 = c - b if i in sharp else (c - a) / 2; t2 = c - b if (i + 1) % n in sharp else (d - b) / 2
        t = np.arange(k)[:, None] / k; out.append((2 * t**3 - 3 * t**2 + 1) * b + (t**3 - 2 * t**2 + t) * t1 + (3 * t**2 - 2 * t**3) * c + (t**3 - t**2) * t2)
    return np.vstack(out)

per = lambda x, step: np.abs((x / step + .5) % 1 - .5) * step          # distance to the nearest multiple of step


class Axis:
    """Limb chart: s = arc length along a smooth centre line, th = angle in degrees from ref (sign * right-hand rule), r = radius."""
    def __init__(s, pts, ref, sign=1, ext=.03):
        P = np.asarray(pts, float); P = np.vstack([P[0] + unit(P[0] - P[1]) * ext, P, P[-1] + unit(P[-1] - P[-2]) * ext]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        t = np.arange(0, L[-1], .0004); C = gaussian_filter1d(np.stack([np.interp(t, L, P[:, k]) for k in range(3)], 1), 40, axis=0, mode="nearest")
        T = unit(np.gradient(C, axis=0)); s.C, s.T, s.sign = C, T, sign; s.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] - ext; s.tree = cKDTree(C)
        R = np.asarray(ref, float); R = np.stack([np.interp(np.linspace(0, 1, len(t)), np.linspace(0, 1, len(R)), R[:, k]) for k in range(3)], 1) if R.ndim > 1 else np.broadcast_to(R, C.shape)
        s.A = unit(R - T * (R * T).sum(1, keepdims=True)); s.B = np.cross(T, s.A)
    def __call__(s, p):
        i = s.tree.query(p)[1]; q = p - s.C[i]; ds = (q * s.T[i]).sum(1); ds = np.where((i == 0) | (i == len(s.C) - 1), ds, np.clip(ds, -.002, .002))
        return s.s[i] + ds, np.degrees(np.arctan2((q * s.B[i]).sum(1) * s.sign, (q * s.A[i]).sum(1))), np.linalg.norm(q - s.T[i] * ds[:, None], axis=1)


# ---- layout in chest-template units (about 0.5 mm) -------------------------------------------------------------------
HEX = [(0, 455), (20, 466), (25, 470), (25, 515), (57, 536), (57, 598), (0, 632), (-57, 598), (-57, 536), (-25, 515), (-25, 470), (-20, 466)]
LEG_A = band([(45, 514), (45, 477), (91, 467), (105, 392), (160, 348), (230, 312)], 10)                       # up over the shoulders
LEG_B = band([(40, 499), (93, 524), (94, 600), (87, 676)], [10, 11, 9, .5])                                    # inner spur
LEG_C = band([(250, 374), (212, 402), (146, 456), (78, 482), (78, 501), (130, 522), (136, 600), (113, 680), (78, 782), (84, 846), (150, 822), (300, 760)], [11, 11, 11, 10, 10, 12, 12, 13, 14, 14, 13, 13])
WEDGE = [(100, 494), (150, 477), (216, 424), (260, 392), (260, 425), (214, 452), (155, 510)]
SIDE = [(118, 505), (155, 516), (214, 458), (260, 432), (600, 432), (600, 900), (60, 900), (100, 780)]
PANTS = [(-1, 886), (67, 886), (84, 872), (156, 846), (300, 786), (600, 660), (600, 2000), (-1, 2000)]
EYE = curve([(8.5, -6.5), (19, 2.5), (29, 10.5), (36.5, 16.5), (37.2, 6), (34, -4), (27.5, -10.5), (19.5, -12.6), (12.5, -11)], (0, 3)) / 1000
RIM = curve([(3.8, -6), (15.5, 6), (28, 15.4), (39.8, 22), (40.4, 7.5), (37, -6), (30, -14.2), (20, -16.8), (10.5, -15)], (0, 3)) / 1000


class Suit:
    def __init__(s, src):
        s.g = GLB(src); g = s.g; s.U = g.U.astype(float); s.W = g.weld[g.F]; s.n = len(s.U)
        s.E = np.unique(np.sort(np.vstack([s.W[:, [0, 1]], s.W[:, [1, 2]], s.W[:, [2, 0]]]), 1), axis=0); a, b = s.E.T; l = np.linalg.norm(s.U[a] - s.U[b], axis=1)
        s.G = sp.coo_matrix((np.r_[l, l], (np.r_[a, b], np.r_[b, a])), (s.n, s.n)).tocsr(); s.D = dict(zip(TIPS, dijkstra(s.G, indices=list(TIPS.values()))))
        A = s.G.copy(); A.data[:] = 1; s.L = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        m = np.stack([s.D[k] - v for k, v in MECH.items()]); s.mi, s.md = m.argmin(0), m.min(0)                # nearest back arm, signed geodesic distance to its root
        s.mdb = s.blur(s.md, 6); s.hand = np.minimum(s.D["rh"], s.D["lh"] - .005)

    def blur(s, x, it):
        for _ in range(it): x = .5 * x + .5 * (s.L @ x)
        return x

    def lowpass(s, U, L):
        """Biharmonic low-pass filter with per-vertex cut-off wavelength L: removes relief, keeps volume."""
        W, n = s.W, s.n; I, J, V = [], [], []; M = np.zeros(n); A = np.linalg.norm(np.cross(U[W[:, 1]] - U[W[:, 0]], U[W[:, 2]] - U[W[:, 0]]), axis=1) / 2
        for k in range(3):
            o, i, j = W[:, k], W[:, (k + 1) % 3], W[:, (k + 2) % 3]; np.add.at(M, o, A / 3); a, b = U[i] - U[o], U[j] - U[o]
            w = np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-12), .05, 5) / 2; I += [i, j, i, j]; J += [j, i, i, j]; V += [-w, -w, w, w]
        M = np.maximum(M, 1e-7); C = sp.coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)).tocsr(); w = M * (2 * np.pi / L) ** 4
        return splu((C.T @ sp.diags(1 / M) @ C + sp.diags(w)).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0).solve(w[:, None] * U)

    def geometry(s):
        U = s.U.copy(); U0 = U.copy()
        s.arm = {1: Axis([(.032, .571, .083), (.046, .541, .115), (.066, .505, .158), (.083, .463, .197), (.089, .443, .225), (.091, .428, .27), (.092, .42, .30), (.10, .41, .345)], [(.9, .35, -.1), (.8, .1, -.2), (.6, -.8, 0), (.5, -.87, 0)], 1),
                 -1: Axis([(-.074, .634, -.02), (-.090, .637, -.061), (-.113, .64, -.12), (-.139, .643, -.165), (-.160, .646, -.187), (-.185, .651, -.200), (-.225, .655, -.214), (-.265, .656, -.232)], [(-.3, .9, -.3), (-.2, .8, -.5), (0, .87, -.5), (0, .87, -.5)], -1)}
        # the rear foot was cut off behind the instep: draw the front lip forward into a toe that rests on the ground
        d = unit(A3(-.86, 0, .5)); c = A3(-.243, 0, -.099); a = (U - c) @ d; y = U[:, 1]; f = (y < .10) & (U[:, 0] < -.18) & (np.abs(U[:, 2] + .09) < .07) & (s.md > .05)
        t = a + ss(.084, .050, y) * ss(-.004, .024, a) * .060; q = np.where(f, t - a, 0); U += d * q[:, None]; U[:, 1] -= np.where(f, np.clip((t - .004) / .078, 0, 1) * .031 * ss(.10, .055, y), 0)
        k = f * ss(.02, .07, t); m = .0215; U[:, 1] = np.where(k > 0, U[:, 1] + k * (U[:, 1] - .012) * .5, U[:, 1]); s.toe = f & (q > .001)
        e = np.cross(A3(0, 1, 0), d); e0 = np.median((U[f & (t > .035)] - c) @ e); lat = (U - c) @ e - e0; k = f * ss(.030, .078, t); U += e * (lat * k * .85)[:, None]; U -= d * (f * ss(.050, .090, t) * .012 * np.clip((lat / .014) ** 2, 0, 1.5))[:, None]
        L = np.full(s.n, .042); e = ss(.030, 0, s.md); L = L * (1 - e) + .0035 * e; p = U0 - HO
        L = np.where(p @ HU > -.035, np.maximum(L, .080 * (s.md > .03)), L)
        h = np.max([ss(-.006, .008, s.arm[sg](U0)[0] - WRI[sg]) * (s.D[k] < .2) for sg, k in ((1, 'rh'), (-1, 'lh'))], 0)
        L = L * (1 - h) + .007 * h; L[s.toe] = .030
        for k, v in MECH.items():                                                       # lumpy knuckle next to the back plate, struts between the joints
            r = v - s.D[k]; j = np.abs(s.D[k][:, None] - np.array(JOINT[k])).min(1); w = ss(.022, .034, j) * (s.D[k] > JOINT[k][0]) * (s.md < 0) * (s.mi == list(MECH).index(k)); L = np.where(w > 0, np.maximum(L, .011 * w), L); w = ss(.080, .068, r) * (s.md < 0) * (s.mi == list(MECH).index(k)); L = np.where(w > 0, np.maximum(L, .020 * w), L)
        U = s.lowpass(U, np.exp(s.blur(np.log(L), 5))); print("max move mm", np.abs(U - U0).max() * 1000)
        U[:, 1] -= U[:, 1].min(); s.U = U; s.g.set_positions(U); s.g.U = U.astype(np.float32)

    # ---- charts ----------------------------------------------------------------------------------------------------
    def charts(s):
        X = MARKS[:, :3]; k = len(X); r = np.linalg.norm(X[:, None] - X[None], axis=2); P = np.c_[np.ones(k), X * 10]; lam = 2e-3
        s.mu = MARKS[:, 3:].mean(0); M = np.block([[-r + lam * np.eye(k), P], [P.T, np.zeros((4, 4))]]); s.rbf = np.linalg.solve(M, np.r_[MARKS[:, 3:] - s.mu, np.zeros((4, 2))])
        s.leg = {-1: Axis([(-.243, .045, -.097), (-.243, .075, -.099), (-.2535, .131, -.09), (-.258, .185, -.069), (-.257, .222, -.045), (-.225, .262, -.032), (-.175, .292, -.034), (-.11, .318, -.036)], (-.8, .25, .6), -1),
                 1: Axis([(.245, .055, .14), (.213, .094, .139), (.166, .14, .148), (.125, .182, .146), (.095, .205, .146), (.064, .236, .13), (.045, .279, .085), (.02, .32, .035)], (.45, .6, .65), 1)}

        s.fing, s.fd, s.fl, s.fax = np.full(s.n, -1), np.full(s.n, 9.), [], []                 # one chart per finger: geodesic distance from its own tip
        for sg, k in ((1, "rh"), (-1, "lh")):
            S = s.arm[sg](s.U)[0]; w = np.nonzero((np.abs(S - WRI[sg]) < .004) & (s.D[k] < .2))[0]; v = np.where((s.D[k] < .25) & (S > WRI[sg]), dijkstra(s.G, indices=w, min_only=True), -1); tips = []
            for i in np.argsort(-v)[:4000]:
                if v[i] < .03: break
                if any(np.linalg.norm(s.U[i] - s.U[j]) < .016 for j in tips) or v[i] < v[s.G[i].indices].max(): continue
                d = dijkstra(s.G, indices=i); rad = lambda a: np.linalg.norm(s.U[np.abs(d - a) < .003] - s.U[np.abs(d - a) < .003].mean(0), axis=1).mean()
                if rad(.016) > .008: continue
                tips.append(i); ln = next((a for a in np.arange(.022, .07, .002) if rad(a) > .0076), .06) - .002; C = [s.U[np.abs(d - a) < .0035].mean(0) for a in np.arange(.006, ln + .004, .006)]
                j = (d < ln + .004) & (d < s.fd); s.fing[j] = len(s.fl); s.fd = np.where(j, d, s.fd); s.fl.append(ln); s.fax.append(Axis([s.U[i]] + C, unit(A3(.2, .9, .3)), sg, .01))
            print("fingers", k, len(tips), np.round(s.fl[-len(tips):], 3))
        s.foot = {}
        for sg, (ank, toe) in {-1: (A3(-.243, .062, -.099), A3(-.86, 0, .5)), 1: (A3(.232, .066, .136), None)}.items():
            q = s.U - ank; f = np.nonzero((np.linalg.norm(q * [1, 0, 1], axis=1) < .13) & (s.U[:, 1] < .06) & (s.md > .03) & (np.sign(s.U[:, 0]) == sg))[0]; P = s.U[f]
            if toe is None: toe = (P[np.argsort(np.linalg.norm((P - ank) * [1, 0, 1], axis=1))[-12:]].mean(0) - ank) * [1, 0, 1]
            toe = unit(toe); N = np.zeros((s.n, 3)); N[s.g.weld] = s.g.N; b = P[N[f, 1] < -.5]
            for _ in range(3): A = np.c_[b[:, 0], b[:, 2], np.ones(len(b)), (b @ toe) ** 2]; k = np.linalg.lstsq(A, b[:, 1], rcond=None)[0]; b = b[b[:, 1] - A @ k < .003]
            n = unit(A3(0, 1, 0)); low = lambda p, k=k, toe=toe: np.c_[p[:, 0], p[:, 2], np.ones(len(p)), (p @ toe) ** 2] @ k
            a = P @ toe; h, t = P[a < np.percentile(a, 8)].mean(0), P[a > np.percentile(a, 97)].mean(0); print("foot", sg, toe.round(2), len(b), h.round(3), t.round(3))
            s.foot[sg] = (Axis([np.r_[h[0], low(h[None])[0] + .016, h[2]], np.r_[t[0], low(t[None])[0] + .009, t[2]]], unit(A3(0, 1, 0)), sg), unit(A3(0, .8, 0) - toe * .62), ank, low)

    def template(s, p):
        o = np.empty((len(p), 2), np.float32); X = MARKS[:, :3]
        for i in range(0, len(p), 200000):
            q = p[i:i + 200000]; r = np.sqrt(np.maximum((q * q).sum(1)[:, None] + (X * X).sum(1) - 2 * q @ X.T, 0)); o[i:i + 200000] = np.c_[-r, np.ones(len(q)), q * 10] @ s.rbf + s.mu
        return o.T

    def recess(s):
        """Depth of each back-arm vertex below the convex hull of its local cross-section (drives the dark channels)."""
        s.roots, s.seam = [], []; dep = np.zeros(s.n); s.mu_s = np.zeros(s.n)
        for i, (k, v) in enumerate(MECH.items()):
            id = np.nonzero((s.mi == i) & (s.md < 0))[0]; D = s.D[k][id]; P = s.U[id]; b = np.arange(.006, v, .006)
            C = np.array([np.average(P, axis=0, weights=np.exp(-((D - q) / .006) ** 2)) for q in b]); C = gaussian_filter1d(C, 1.2, axis=0, mode="nearest"); T = unit(np.gradient(C, axis=0)); j = cKDTree(C).query(P)[1]
            s.mu_s[id] = b[j] + ((P - C[j]) * T[j]).sum(1)
            for u in range(len(b)):
                m = j == u; q = P - C[u]; z = q @ T[u]; near = (np.abs(z) < .006) & (np.abs(j - u) < 3)
                if m.sum() == 0 or near.sum() < 6: continue
                x = unit(np.cross(T[u], A3(.3, .8, .5))); y = np.cross(T[u], x); Q = np.c_[q @ x, q @ y]; H = ConvexHull(Q[near]); dep[id[m]] = np.maximum(-(Q[m] @ H.equations[:, :2].T + H.equations[:, 2]).max(1), 0)
            a, c = (np.average(P, axis=0, weights=np.exp(-((D - v + q) / .003) ** 2)) for q in (.030, .062)); t = unit(c - a); q = P[(D > v - .036) & (D < v - .012)] - a; q = np.linalg.norm(q - (q @ t)[:, None] * t, axis=1)
            s.roots.append((a - t * .022, t, np.percentile(q, 90) + .0005)); print("root", k, a.round(3), t.round(2), s.roots[-1][2].round(4)); s.seam.append([(C[u], T[u]) for x in JOINT[k] for u in (np.argmin(np.abs(b - x + .0165)), np.argmin(np.abs(b - x - .0165))) if x < v - .03])
        dep = s.blur(dep, 2); a, b = s.E.T; on = dep > .0010; m = on[a] & on[b]; l = connected_components(sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (s.n, s.n)), False)[1]
        s.dep = np.where(np.bincount(l, minlength=l.max() + 1)[l] > 25, dep, np.minimum(dep, .0007))                # stray slivers stay gold
        s.slot = []                                                                          # straight dark channel along each strut, centred on the sculpted recess
        for i, k in enumerate(MECH):
            J = JOINT[k] + (MECH[k] - .004,)
            for u, (a, b) in enumerate(zip(J, J[1:])):
                e = .030
                if b - a < .1: continue
                a += .022 * (u == 2)
                id = np.nonzero((s.mi == i) & (s.md < 0) & (s.mu_s > a + e) & (s.mu_s < b - e))[0]; P = s.U[id]; g = s.mu_s[id]; A = np.c_[g - g.mean(), np.ones(len(g))]; k3 = np.linalg.lstsq(A, P, rcond=None)[0]; T = unit(k3[0]); c = k3[1]
                x = unit(np.cross(T, A3(.3, .8, .5))); y = np.cross(T, x); q = P - c; z = q @ T; th = np.arctan2(q @ y, q @ x); w = np.maximum(dep[id] - .0004, 0); G = np.radians(np.arange(0, 360, 5))
                H = (w[:, None] * np.exp((np.cos(th[:, None] - G) - 1) / .06)).sum(0) / np.exp((np.cos(th[:, None] - G) - 1) / .06).sum(0); h2 = H.copy()
                if (k, u) == ("ur", 2): o = A3(0, -.4, 1); o = unit(o - T * (o @ T)); s.slot.append((i, c, T, o, np.cross(T, o), np.zeros(2), z.min() + .013, z.max() - .013))      # the face seen from the front
                for n in range(3):
                    j = h2.argmax()
                    if n == 2 and h2[j] < 3.5e-4: break
                    o = np.cos(G[j]) * x + np.sin(G[j]) * y; m = np.cross(T, o); print("slot", k, u, n, int(np.degrees(G[j])), round(H[j] * 1e3, 2), np.round([z.min(), z.max()], 3), "r", np.linalg.norm(q - z[:, None] * T, axis=1).mean().round(4))
                    r = q @ o > .002; W = w[r] * np.exp(-((q[r] @ m) / .005) ** 2); B = np.c_[z[r], np.ones(r.sum())]; f = np.linalg.lstsq(B * W[:, None], (q[r] @ m) * W, rcond=None)[0] if H[j] > 2e-4 else np.zeros(2)
                    if np.abs(f @ [z.max(), 1]) > .006 or np.abs(f @ [z.min(), 1]) > .006: f[:] = 0
                    s.slot.append((i, c, T, o, m, f, z.min() + .013, z.max() - .013)); h2 = np.where(np.cos(G - G[j]) > .2, -1, h2)

    # ---- texels ----------------------------------------------------------------------------------------------------
    def raster(s):
        g = s.g; m = g.raster(RES); hit = np.zeros(len(g.F), bool); hit[m["fid"][m["mask"]]] = True; k = np.nonzero(~hit)[0]      # sub-texel faces get their centroid texel
        c = np.clip((g.UV[g.F[k]].mean(1) * RES - .5).round().astype(int), 0, RES - 1); q = ~m["mask"][c[:, 1], c[:, 0]]; k, c = k[q], c[q]; m["mask"][c[:, 1], c[:, 0]] = True; m["fid"][c[:, 1], c[:, 0]] = k
        for a, v in (("pos", g.P), ("nrm", g.N), ("tan", g.T[:, :3])): m[a][c[:, 1], c[:, 0]] = v[g.F[k]].mean(1)
        s.mask = m["mask"]; s.p, s.nr = m["pos"][s.mask].astype(float), unit(m["nrm"][s.mask].astype(float)); t = m["tan"][s.mask]; s.t = unit(t - s.nr * (t * s.nr).sum(1, keepdims=True)); s.f = m["fid"][s.mask]
        s.b = np.cross(s.nr, s.t) * g.T[g.F[s.f, 0], 3:4]; s.vi = s.W[s.f]; print("texels", len(s.p), "size mm", 1000 * np.sqrt(np.linalg.norm(np.cross(g.P[g.F[:, 1]] - g.P[g.F[:, 0]], g.P[g.F[:, 2]] - g.P[g.F[:, 0]]), axis=1).sum() / 2 / len(s.p)))
        A, B, C = (s.U[s.vi[:, k]] for k in range(3)); s.tri = (A, B - A, C - A); s.part()

    def tex(s, v, p, i):
        """Vertex field at points p on the planes of texels i (barycentric, extrapolating slightly)."""
        A, e1, e2 = (q[i] for q in s.tri); d = p - A; a, b, c, u, w = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1), (d * e1).sum(1), (d * e2).sum(1); q = a * c - b * b + 1e-30
        y, z = np.clip((c * u - b * w) / q, -.2, 1.2), np.clip((a * w - b * u) / q, -.2, 1.2); V = v[s.vi[i]]; return V[:, 0] * (1 - y - z) + V[:, 1] * y + V[:, 2] * z

    def part(s):
        U = s.U; lab = np.zeros(s.n, int)                                                # 0 torso, 1 head/neck, 2/3 arm +/-, 4/5 leg +/-, 6 back arm
        for i, sg in ((2, 1), (3, -1)):
            S, th, r = s.arm[sg](U); lab[(s.D["rh" if sg > 0 else "lh"] < .43) & (S > -.02) & (r < .07) & (s.md > 0)] = i
        for i, sg in ((4, 1), (5, -1)):
            lab[(U[:, 1] < .335) & ((U[:, 0] > -.015) if sg > 0 else (U[:, 0] <= -.015)) & (s.md > 0) & (s.hand > .3)] = i
        lab[((U - HO) @ HU > -.035 - .67 * ((U - HO) @ HF + .046) - .004) & (lab == 0) & (s.md > .02)] = 1; lab[s.md < -.022] = 6
        s.lab = lab[s.vi[np.arange(len(s.p)), 0]]

    def paint(s):
        s.raster(); n = len(s.p); s.alb = np.zeros((n, 3), np.float32); s.met, s.rou, s.emi, h = (np.zeros(n, np.float32) for _ in range(4)); gx, gy = np.zeros(n, np.float32), np.zeros(n, np.float32); e = .00012
        for k, fn in enumerate((s.torso, s.head, s.arms, s.arms, s.legs, s.legs, s.mech)):
            i = np.nonzero(s.lab == k)[0]
            for c in np.array_split(i, max(1, len(i) // 700000)):
                H = [fn(s.p[c] + o, c, k)[1] for o in (e * s.t[c], -e * s.t[c], e * s.b[c], -e * s.b[c])]; lay, _ = fn(s.p[c], c, k)
                s.alb[c], s.met[c], s.rou[c], s.emi[c] = lay.c, lay.m, lay.r, lay.e; gx[c], gy[c] = (H[0] - H[1]) / (2 * e), (H[2] - H[3]) / (2 * e)
            print("part", k, len(i))
        v = unit(np.stack([-gx, -gy, np.ones(n)], 1)); s.nrm = v

    def bake(s):
        ao = s.occlusion(); g = s.g
        def put(v):
            o = np.zeros((RES, RES, v.shape[1]), np.float32); o[s.mask] = v; return GLB.dilate(o, s.mask)
        half = lambda a: a.reshape(RES // 2, 2, RES // 2, 2, -1).mean((1, 3)); q = lambda a: np.clip(a + .5, 0, 255).astype(np.uint8)
        g.set_image("albedo", q(put(s.alb))); g.set_image("normal", q(put(s.nrm.astype(np.float32) * 127.5 + 127.5)))
        i = np.arange(len(s.p)); g.set_image("orm", q(half(put(np.stack([np.clip(s.tex(ao, s.p, i), 0, 1), s.rou, s.met], 1).astype(np.float32) * 255))))
        g.set_image("emissive", q(put(s.emi[:, None] * np.array([[215, 238, 255]], np.float32))))

    def occlusion(s, k=48):
        import trimesh
        U = s.U; m = trimesh.Trimesh(U, s.W, process=False); N = np.zeros((s.n, 3)); N[s.g.weld] = s.g.N; r = np.random.default_rng(1); d = unit(r.normal(size=(k, 3))); hit = np.zeros(s.n); w = np.zeros(s.n)
        for v in d:
            c = N @ v; f = np.nonzero(c > .05)[0]; t = m.ray.intersects_first(U[f] + N[f] * .0012 + v * .0008, np.broadcast_to(v, (len(f), 3))); w[f] += c[f]; hit[f] += c[f] * (t >= 0)
        return s.blur(1 - .85 * hit / np.maximum(w, 1e-6), 2)

    # ---- patterns --------------------------------------------------------------------------------------------------
    def torso(s, p, i, k):
        a, y = s.template(p); x = np.abs(a); L = Layer(len(p)); u = .0005                      # template unit in metres
        L.red(); w = Layer(len(p)); w.red(); s.neckweb(w, p); L.over((y - 500) * u, w)
        d = np.abs(a); L.groove(d * u * np.where((y > 636) & (y < 886), 1, 99), .0005)          # abdomen: centre seam and chevrons
        for y0 in (688, 736, 786, 838): L.groove(np.where((y > 640) & (x < 105), np.abs(y - y0 + 34 * (x / 62) ** .8) * u * .8, 9), .0005)
        L.fill(sdf(SIDE, x, y) * u, "navy"); L.gold(sdf(grow(WEDGE, 8), x, y) * u); w = Layer(len(p)); w.red(); s.neckweb(w, p); L.over(sdf(WEDGE, x, y) * u, w)
        sp_ = sdf(SIDE, x, y) < 0
        for y0 in (598, 668, 738): L.groove(np.where(sp_ & (x > 158), np.abs(y - y0 - 22 * (np.abs(x - 190) / 22).clip(0, 1) + 22) * u, 9), .0005, soft=1)
        L.side = sdf(SIDE, x, y); L.fill(sdf(PANTS, x, y) * u, "navy")
        for r in (13, 25, 37): L.groove(np.where((x > 62 + r * .6) & (x < 170), np.abs(y - np.interp(x, [66, 84, 156, 300], [888, 874, 848, 788]) - r), 99) * u, .0006, soft=1)
        L.gold(np.where(x < 78, np.abs(y - 884) * u - .0021, 9))
        for P in (LEG_C, LEG_A, LEG_B, HEX): L.gold(sdf(grow(P, 8), x, y) * u)
        for P in (LEG_C, LEG_A, LEG_B, HEX):
            q = sdf(P, x, y); L.fill(q * u, "navy", h=.0002)
        q = np.minimum.reduce([sdf(P, x, y) for P in (LEG_C, LEG_A, LEG_B, HEX)]); L.groove(np.abs(q + 5) * u, .00035, soft=1)
        L.light(p, [(108, 834), 9, 4.2, -21], x, y, u)
        for c, T, r in s.roots:                                                             # round socket collar around each back-arm root
            q = p - c; z = q @ T; q = np.linalg.norm(q - z[:, None] * T, axis=1); q = np.where(z > -.022, q, 9)
            L.fill(s.tex(s.mdb, p, i) - .001, "gold"); L.fill(q - r - .0085, "navy"); L.fill(q - r - .0055, "gold"); out = s.tex(s.mdb, p, i); L.groove(np.where(out > .003, np.abs(q - r - .0055), 9), .0005); L.h += np.where(out > .003, .0006 * np.exp(-((q - r - .0035) / .0012) ** 2), 0).astype(np.float32)
        return L, L.h

    def neckweb(s, L, p):
        q = p - NO; h = q @ NU; v = q - h[:, None] * NU; r = np.linalg.norm(v, axis=1); f = np.degrees(np.arctan2(v @ NR, v @ NF)); t = .80 * r - .60 * h
        st = 20.; w = np.abs((f / st) % 1 - .5) * 2; L.groove(np.radians(per(f, st)) * r, .00055); L.groove(per(t + .0042 * (1 - w ** 2) + .003, .0125), .00055)

    def head(s, p, i, k):
        q = p - HO; x, y, z = q @ HR, q @ HU, q @ HF; L = Layer(len(p)); L.red(); jaw = -.074 - .67 * (z - .009) - y       # > 0: neck side
        c = A3(0, -.028, .0); ax = unit(A3(0, .022, .055)); d = np.stack([x, y - c[1], z], 1); R = np.linalg.norm(d, axis=1); d = d / R[:, None]; th = np.arccos(np.clip(d @ ax, -1, 1)); up = unit(A3(0, 1, 0) - ax * ax[1])
        f = np.degrees(np.arctan2(np.abs(d[:, 0]), d @ up)); F = np.array([0, 27, 56, 90, 122, 151, 180.]); j = np.clip(np.searchsorted(F, f) - 1, 0, len(F) - 2); w = (f - F[j]) / (F[j + 1] - F[j]); m = np.sin(np.pi * w)
        W = Layer(len(p)); W.red(); g = np.radians(np.minimum(f - F[j], F[j + 1] - f)) * np.sin(th) * R; g = np.where(th < .36, np.radians(np.abs(f[:, None] - F[::2]).min(1)) * np.sin(th) * R, g); W.groove(g, .00062)
        T = th + .055 * m; W.groove(np.min([np.abs(T - t) for t in (.36, .62, .90, 1.20, 1.52, 1.86, 2.20, 2.54)], 0) * R, .00062)
        N = Layer(len(p)); N.red(); s.neckweb(N, p); L.over(jaw, W); L.over(-jaw, N); L.groove(np.abs(jaw), .0009)
        X = np.abs(x); fr = z > .0; e, o = np.where(fr, sdf(EYE, X, y), 9), np.where(fr, sdf(RIM, X, y), 9)
        L.fill(o, "black", h=.0011, bev=.0012); L.fill(e, "lens", h=-.0003, bev=.0010); return L, L.h

    def arms(s, p, i, k):
        sg = 1 if k == 2 else -1; S, th, r = s.arm[sg](p); a = np.abs(th); L = Layer(len(p)); c = np.cos(np.radians(th)); ar = np.radians(1) * r
        s.web(L, S, th, r, .0125, 30); E, Wr = ELB[sg], WRI[sg]
        A = s.arm[sg]; b = A.B[-1]; lat = (p - A.C[-1]) @ b + .004; nb = np.sqrt(np.maximum(1 - (s.nr[i] @ b) ** 2, 0)); nt = np.sqrt(np.maximum(1 - (s.nr[i] @ A.T[-1]) ** 2, 0)); H = Layer(len(p)); H.red()      # hand: planar web, line width corrected for slope
        k3 = np.abs((lat / .0092) % 1 - .5) * 2; H.groove(np.where(nb > .6, per(lat, .0092) / np.maximum(nb, .1), 9), .0005); H.groove(np.where(nt > .5, per(S + .0036 * (1 - k3 ** 2), .0125) / np.maximum(nt, .1), 9), .0005); L.over(WRI[sg] - .004 - S, H)
        fg = s.fing[s.vi[i]].max(1)                                                          # fingers: closed rings and three straight seams, plain cap at the tip
        for n in np.unique(fg[fg >= 0]):
            q = np.nonzero(fg == n)[0]; v = s.fd.copy(); v[s.fing != n] = s.fl[n] + .006; d = s.tex(v, p[q], i[q]); _, ft, fr = s.fax[n](p[q]); G = Layer(len(q)); G.red(); G.groove(np.where(d > .0095, np.radians(per(ft, 120)) * fr, 9), .00045)
            G.groove(np.where(d < s.fl[n] - .003, np.abs(((d - .009) / .0115 + .5) % 1 - .5) * .0115, 9), .00045); G.groove(np.abs(d - s.fl[n]), .0005); L.over(d - s.fl[n], G, q)
        # upper arm: navy with a red webbed outer strip
        up = S - (E - .004 + .008 * c); L.fill(np.maximum(up, (52 - a) * ar), "navy", h=.0002); L.groove(np.where(up < 0, np.abs((52 - a) * ar), 9), .0006)
        for q in (.030, .062): L.groove(np.where((a > 60) & (up < -.006), np.abs(S - (E - .02 - q) - .010 * np.abs((a - 110) / 50)), 9), .0005, soft=1)
        L.fill(np.abs(up + .003) - .009, "navy", h=.0002)
        e = S - (E + .008 * c); L.gold(np.abs(e - .0045) - .0045 - .002 * c, .0007); L.groove(np.abs(e - .0045), .0004, soft=1)
        # gauntlet: pointed plate on the back of the forearm, closed cuff at the wrist
        back = Wr - .016 - .050 * np.clip(1 - a / 105, 0, 1) ** 1.05; g = np.maximum((back - S) * .72, S - Wr); L.gold(g, .0010); L.groove(np.where(a < 88, np.abs(g + .0032), 9), .00035, soft=1)
        L.light(p, [(0, 0), 5.5, 2.0, 0], (S - (Wr - .013)) * 1000, (th - 48) * ar * 1000, .001)
        # shoulder cap
        j, m = SHO[sg]; q = p - j; z = CAP[0] - q @ m; w, _ = s.torso(p, i, 0); L.fill(S - (CAP[1] + .012 * c), "navy", h=.0006); L.over(-z, w); rim = S - (CAP[1] + .012 * c); L.gold(np.abs(rim + .0035 + .002 * c) - .0045 - .003 * c, .0010); v = unit(A3(0, 1, 0) - m * m[1]); L.gold(np.where(w.side > -1, np.abs(z) - .0022, 9), .0006); L.groove(np.where(q @ v > -.006, np.abs(z + .0095), 9), .0006, soft=1)
        L.light(p, [(0, 0), 5.5, 2.4, 0], (th - 52) * ar * 1000, (S - (CAP[1] - .011)) * 1000, .001)
        return L, L.h

    def web(s, L, S, th, r, step, st, off=0.):
        L.red(); w = np.abs((th / st) % 1 - .5) * 2; L.groove(np.radians(per(th, st)) * r, .0005); L.groove(per(S + off + step * .28 * (1 - w ** 2), step), .0005)

    def legs(s, p, i, k):
        sg = 1 if k == 4 else -1; S, th, r = s.leg[sg](p); a = np.abs(th); ar = np.radians(1) * r; L = Layer(len(p)); s.web(L, S, th, r, .0185, 36); B = BOOT[sg]; v = np.clip(1 - a / 70, 0, 1)
        top = B - S - .014 * v                                                            # > 0 inside the boot
        L.fill(top, "navy"); t2 = top - .0 ; L.gold(np.abs(top + .000) - .0022, .0007); L.fill(np.abs(top + .009 + .006 * v) - .0065 - .006 * v, "navy", h=.0002); L.gold(np.abs(top + .018 + .012 * v) - .0022, .0007)
        up = -top - .024 - .012 * v
        X, Y = a * ar * 1000, up * 1000
        for P in ([(0, 14), (14, 20), (24, 32), (24, 48), (16, 60), (16, 150)], [(48, 5), (48, 58), (56, 68), (56, 170)]): L.groove(seg(P, X, Y) / 1000, .0006, soft=1)
        F, m, o, low = s.foot[sg]; fs, ft, fr = F(p); w = Layer(len(p)); w.AA = .0002 if sg > 0 else .0003; tip = F.s[-1] - .03 - .013; s.web(w, fs, ft, fr, .021, 45, .006); v = Layer(len(p)); v.red(); w.over(tip - .003 - fs, v); w.groove(np.abs(fs - tip + .003), .0006); q = (p - o) @ m; L.over(q, w); L.groove(np.abs(q), .0008)
        q = p[:, 1] - low(p); L.fill(np.where(np.abs(p[:, 1]) < .06, q - .0045, 9), "sole", h=-.0004); return L, L.h

    def mech(s, p, i, k):
        L = Layer(len(p)); L.base("gold"); d = s.tex(s.dep, p, i); m = s.tex(s.mu_s, p, i); J = np.array([JOINT[a] for a in MECH])[s.mi[s.vi[i, 0]]]; j = np.abs(m[:, None] - J).min(1)
        j0 = J[:, 0]; d = np.where(m < j0 - .060, np.where(m > .02, d, 0), 0); L.fill(.0010 - d, "channel", h=-.0004); L.groove(np.where(d > .0013, per(m, .0055), 9), .0005);
        for k, c, T, o, mm, f, z0, z1 in s.slot:
            v = p - c; z = v @ T; q = (s.mi[s.vi[i, 0]] == k) & (v @ o > .001) & (np.linalg.norm(v, axis=1) < .2); l = np.abs(v @ mm - f[0] * z - f[1]); e = np.minimum(z - z0, z1 - z); w = np.where(q, np.maximum(l - .0031, (l - e) * .7), 9)
            L.fill(w, "channel", h=-.0008); L.groove(np.where(w < -.0008, per(z - z0, .0062), 9), .00045); L.groove(np.abs(w - .0010), .0003, soft=1)
        return L, L.h


class Layer:
    """Colour / metal / roughness / emission / height stack with 0.2 mm antialiased edges and bevelled steps."""
    MAT = dict(red=(RED, .72, .30), navy=(NAVY, .45, .36), gold=(GOLD, .85, .33), black=(DARK, .1, .14), lens=(WHITE, 0, .25), sole=(DARK, .1, .55), channel=(rgb("15181F"), .6, .38))
    AA = .0002
    def __init__(s, n): s.c, s.m, s.r, s.e, s.h = np.zeros((n, 3), np.float32), np.zeros(n, np.float32), np.ones(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
    def base(s, k): c, m, r = s.MAT[k]; s.c[:] = c; s.m[:] = m; s.r[:] = r
    def red(s): s.base("red")
    def mix(s, w, c, m, r, e=0.): s.c += (c - s.c) * w[:, None]; s.m += (m - s.m) * w; s.r += (r - s.r) * w; s.e += (e - s.e) * w
    def fill(s, d, k, h=0., bev=.0008):
        w = ss(s.AA, -s.AA, d).astype(np.float32); s.mix(w, *s.MAT[k], e=float(k == "lens")); q = ss(.0002, -bev, d); s.h = (s.h * (1 - ss(s.AA, -s.AA * 2, d)) + h * q).astype(np.float32)
    def gold(s, d, h=.0005): s.fill(d, "gold", h, .0012)
    def groove(s, d, w, soft=0):
        k = ss(w + s.AA, w - s.AA, d) * (.55 if soft else .92); s.c += (WEB * (1 if not soft else 0) + (s.c * .25 if soft else 0) - s.c) * k[:, None].astype(np.float32); s.r += (.5 - s.r) * k * .6; s.m += (.3 - s.m) * k * .6
        s.h = s.h - (w * .8 * np.exp(-(d / (w * 1.25)) ** 2)).astype(np.float32)
    def over(s, d, o, q=slice(None)):
        w = ss(s.AA, -s.AA, d).astype(np.float32); s.c[q] += (o.c - s.c[q]) * w[:, None]
        for k in "mreh": v = getattr(s, k).copy(); v[q] += (getattr(o, k) - v[q]) * w; setattr(s, k, v)
    def light(s, p, box, x, y, u):
        (cx, cy), a, b, rot = box; t = np.radians(rot); X, Y = x - cx, y - cy; X, Y = X * np.cos(t) + Y * np.sin(t), -X * np.sin(t) + Y * np.cos(t)
        d = np.maximum(np.abs(X) - a, np.abs(Y) - b) * u; s.fill(d - .0011, "black", .0006); s.fill(d, "lens", .0003, .0006)


def frame(yaw, pitch, roll):
    y, r, t = np.radians([yaw, roll, pitch]); f = A3(np.sin(y), 0, np.cos(y)); a = np.cross(A3(0, 1, 0), f); b = np.cross(f, a); R = np.cos(r) * a + np.sin(r) * b; u = np.cross(f, R); F = np.cos(t) * f + np.sin(t) * u; return R, np.cross(F, R), F
HO = A3(-.0403, .7100, .0949); HR, HU, HF = frame(10, -4, 4)                                  # head symmetry frame
NO = A3(-.032, .641, .067); NU = unit(A3(-.004, .019, .013)); NF = A3(-.0648, .5882, .0683) - NO; NF = unit(NF - NU * (NF @ NU)); NR = np.cross(NU, NF)
ELB, WRI, CAP, BOOT = {1: .168, -1: .168}, {1: .298, -1: .293}, (.008, .062), {1: .185, -1: .170}
SHO = {1: (A3(.032, .571, .083), unit(A3(.66, -.39, .64))), -1: (A3(-.074, .634, -.02), unit(A3(-.66, .39, -.64)))}   # shoulder joints and lateral directions
JOINT = dict(ul=(.19, .36, .605, .84), ur=(.15, .33, .515, .755), lr=(.18, .425, .58, .81), ll=(.15, .36, .565, .765))   # knuckles, geodesic from the tip


def main():
    a = sys.argv[1:]; out = a[1] if len(a) > 1 else ROOT / "models/iron_spider.glb"
    with tempfile.NamedTemporaryFile(suffix=".glb") as t:
        src = a[0] if a else t.name
        if not a: t.write(subprocess.check_output(["git", "-C", str(ROOT), "show", BASE])); t.flush()
        s = Suit(src)
    s.geometry(); s.charts(); s.recess(); s.paint(); s.bake(); s.g.save(out); print("wrote", out)

if __name__ == "__main__": main()
