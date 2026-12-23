#!/usr/bin/env python3
"""In-place refinement of models/spider-gwen.glb: local smoothing + repaint locked to the sculpted seams.
Topology and UVs are untouched.   python3 pipeline/chars/spider-gwen/refine.py [input.glb] [output.glb]
Default input is the committed GLB (git show bb14404:models/spider-gwen.glb). Units are metres; picks are (view az, x mm, y mm)."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "pipeline"))
from glbio import GLB, unit

BASE = "bb14404:models/spider-gwen.glb"
RES = 4096          # albedo atlas; normal/ORM/emissive are stored at half size
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)
WHITE, BLACK, PINK, WEB, RIM = rgb("ECEDF1"), rgb("0E0E12"), rgb("C8486A"), rgb("A3CBE6"), rgb("8E1238")
MAG, PURPLE, TEAL, SOLE, RUBBER = rgb("C24FC8"), rgb("4A1466"), rgb("2F8583"), rgb("E9E8E2"), rgb("23262B")


class Surf:
    """Welded mesh graph: groove-following paths, region growing, normal-only smoothing."""
    def __init__(s, g):
        s.g, s.U, s.W, s.n = g, g.U.astype(float), g.weld[g.F], len(g.U)
        s.E = np.unique(np.sort(np.vstack([s.W[:, [0, 1]], s.W[:, [1, 2]], s.W[:, [2, 0]]]), 1), axis=0); s.update()
        a, b = s.E.T; A = sp.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (s.n, s.n)).tocsr()
        s.L = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        w = 1 / np.maximum(s.l, 1e-5); A = sp.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (s.n, s.n)).tocsr(); s.Ls = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A   # 1/length weights keep texel shapes

    def update(s):
        tri = s.U[s.W]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); N = np.zeros((s.n, 3))
        for k in range(3): np.add.at(N, s.W[:, k], fn)
        s.N = unit(N); a, b = s.E.T; d = s.U[b] - s.U[a]; s.l = np.linalg.norm(d, axis=1) + 1e-9
        k = ((s.N[b] - s.N[a]) * d).sum(1) / s.l ** 2; mn, mx = np.zeros(s.n), np.zeros(s.n)
        for i in (a, b): np.minimum.at(mn, i, k); np.maximum.at(mx, i, k)
        s.cc, s.cx = np.clip(-mn / 400, 0, 1), np.clip(mx / 400, 0, 1)      # concavity / convexity, 1 = 2.5 mm radius

    def graph(s, w): a, b = s.E.T; return sp.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (s.n, s.n)).tocsr()

    def pick(s, az, x, y, clip=None, rad=.0025, snap=.004):
        A = np.radians(az); r, f = np.array([np.cos(A), 0, -np.sin(A)]), np.array([np.sin(A), 0, np.cos(A)])
        d = np.hypot(s.U @ r - x / 1000, s.U[:, 1] - y / 1000); ok = s.N @ f > 0
        if clip is not None: ok &= clip(s.U)
        while not (ok & (d < rad)).any(): rad *= 1.5
        c = np.nonzero(ok & (d < rad))[0]; z = s.U[c] @ f; c = c[z > z.max() - .006]
        return c[np.argmin(d[c] - snap * s.cc[c] * (rad < .004))]

    def path(s, ids, closed=True, ok=None, free=False):
        c = s.cc * (not free); a, b = s.E.T; w = s.l * (.06 + (1 - (c[a] + c[b]) / 2) ** 2)
        if ok is not None: w = w * np.where(ok[a] & ok[b], 1, 60)
        G = s.graph(w); ids = list(ids) + ([ids[0]] if closed else []); out = [ids[0]]
        for i, j in zip(ids, ids[1:]):
            p = dijkstra(G, indices=i, return_predecessors=True)[1]; q = [j]
            while q[-1] != i: q.append(p[q[-1]])
            out += q[::-1][1:]
        return out

    def faces(s):
        """Face adjacency; crossing cost = turning angle in excess of an 8 mm radius bend (concave, and separately convex)."""
        if not hasattr(s, "fa"):
            W = s.W; e = np.sort(np.vstack([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), 1); f = np.tile(np.arange(len(W)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, f = e[o], f[o]
            s.fe, a, b = e[::2], f[::2], f[1::2]; tri = s.U[W]; s.fc = tri.mean(1); s.fn = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
            d = s.fc[b] - s.fc[a]; l = np.linalg.norm(d, axis=1) + 1e-9; ang = np.arccos(np.clip((s.fn[a] * s.fn[b]).sum(1), -1, 1)); x = np.maximum(ang - l / .008, 0)
            conc = (d * s.fn[a]).sum(1) > 0; s.fa = (a, b, l, x * conc, x * ~conc)
        return s.fa

    def hit(s, az, x, y, clip=None):
        """Face under a view point (front-most, optionally clipped)."""
        s.faces(); A = np.radians(az); r, f = np.array([np.cos(A), 0, -np.sin(A)]), np.array([np.sin(A), 0, np.cos(A)]); P = np.stack([s.U @ r, s.U[:, 1]], 1)[s.W] - [x / 1000, y / 1000]
        c = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; q = (c(P[:, 0], P[:, 1]) >= 0) & (c(P[:, 1], P[:, 2]) >= 0) & (c(P[:, 2], P[:, 0]) >= 0) & (s.fn @ f > 0)
        if clip is not None: q &= clip(s.fc)
        k = np.nonzero(q)[0]
        if len(k): return k[np.argmax(s.fc[k] @ f)]
        d = np.linalg.norm(P.mean(1), axis=1) + 9 * ((s.fn @ f <= 0) | (~clip(s.fc) if clip is not None else False)); return d.argmin()

    def grow(s, seeds, convex=0, ok=None, cap={}):
        """Seeded watershed over faces: creases act as walls. Returns a label per face."""
        a, b, l, cv, cx = s.faces(); w = .02 * l + .02 * cv + .02 * convex * cx; n = len(s.W)
        if ok is not None: w = w + ~(ok[a] & ok[b]) * 1.
        G = sp.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr(); D = np.stack([dijkstra(G, indices=np.asarray(q), min_only=True) for q in seeds])
        for i, c in cap.items(): D[i] = np.where(D[i] < c, 0, 9)                # capped sets win nearby and stay out elsewhere
        return D.argmin(0)

    def smooth(s, w, it, lam=.6, mu=None):
        """Weighted Laplacian (Taubin when mu is given). Everything is repainted by position, so sliding is harmless."""
        for _ in range(it):
            for q in ([lam] if mu is None else [lam, mu]):
                d = s.Ls @ s.U - s.U; s.U = s.U + d * (w * q)[:, None]
        s.update()
    blur = lambda s, x, it: x if it == 0 else s.blur(s.L @ x * .5 + x * .5, it - 1)


def resample(P, corners, sig, step=.0003):
    """Smooth a closed polyline between fixed corner points; returns dense samples and tangents."""
    out = []; idx = sorted(np.argmin(np.linalg.norm(P - c, axis=1)) for c in corners) or [0]; P = P[:-1]; n = len(P)
    for i, j in zip(idx, idx[1:] + [idx[0] + n]):
        Q = P[np.arange(i, j + 1) % n]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        t = np.arange(0, L[-1], step); Q = np.stack([np.interp(t, L, Q[:, k]) for k in range(3)], 1)
        k = int(4 * sig / step)
        if corners is not None and len(corners):                              # odd reflection keeps the corners put
            k = min(k, len(Q) - 1); R = np.vstack([2 * Q[0] - Q[k:0:-1], Q, 2 * Q[-1] - Q[-2:-k - 2:-1]]); R = gaussian_filter1d(R, sig / step, axis=0)[k:k + len(Q)]
        else: R = gaussian_filter1d(Q, sig / step, axis=0, mode="wrap")
        out.append(R)
    P = np.vstack(out); T = unit(np.roll(P, -3, 0) - np.roll(P, 3, 0)); return P, T


class Painter:
    def __init__(s, src):
        s.g = GLB(src); s.S = Surf(s.g); s.S0 = Surf(s.g); s.arms = {}      # S0 keeps the crisp original for seam tracing

    def geometry(s):
        S = s.S; U0 = S.U.copy(); x, y, z = S.U.T
        head = ss(1.05, 1.25, np.sqrt(((x + .001) / .052) ** 2 + ((y - 1.018) / .062) ** 2 + ((z - .062) / .058) ** 2)); neck = np.where(y < 1.0, ss(.034, .044, np.hypot(x, z - .012)), 1)
        w = ss(.948, .966, y) * ss(.052, .030, z) * head * neck              # hood shell and lining move together; rim, face and neck stay
        S.smooth(S.blur(w, 3) * (w > 0), 90); d = S.U - U0; m = np.linalg.norm(d, axis=1, keepdims=True); S.U = U0 + d * np.where(m > 0, .006 * np.tanh(m / .006) / np.maximum(m, 1e-9), 0); S.update()
        x, y, z = S.U.T; wr = np.zeros(S.n)
        for c, r in (((.068, .845, .045), .036), ((.045, .765, .045), .032), ((-.045, .770, .045), .032), ((-.055, .838, .035), .026), ((-.014, 1.061, .10), .013), ((.029, 1.060, .10), .013)):   # pinched folds at bust side / waist
            wr = np.maximum(wr, ss(1, .55, np.linalg.norm((S.U - c) / r, axis=1)))
        S.smooth(wr * ((y < .872) | (y > 1.04)) * (abs(x) < .082) * ((y < 1) | (z > .06)), 30)
        for sg in (1, -1):                                                   # forearm panel grooves -> flat glove, hems stay
            A = s.arm(sg); wa = np.zeros(S.n); cu = np.interp(A["th"], *A["cuff"]); q = S.U[A["id"], 1]
            wa[A["id"]] = ss(cu - .006, cu - .012, q) * ss(A["hem"] + .007, A["hem"] + .013, q) * (1 - ss(.578, .570, q) * ss(20, 0, A["th"]) * ss(-150, -130, A["th"]))
            S.smooth(S.blur(wa, 2) * (wa > 0), 30)
        body = ss(.11, .13, y); body[(y < .215) & (z < -.13)] = 0
        S.smooth(body * .8, 3, .5, -.52)                                     # Taubin: remove decimation chatter
        print("max move mm", np.abs(S.U - U0).max() * 1000); s.g.set_positions(S.U); s.g.U = S.U.astype(np.float32)

    def arm(s, sg):
        """Forearm + hand in cylindrical coordinates; th: 0 front, +90 outer, -90 toward the body."""
        S = s.S; U = S.U
        if sg not in s.arms:
            a, b = S.E.T; ok = (U[:, 1] < .80) & (U[:, 0] * sg > .055) & (U[:, 1] > .45); m = ok[a] & ok[b]
            l = connected_components(sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (S.n, S.n)), False)[1]
            i = np.nonzero(l == l[np.argmin(np.linalg.norm(U - [sg * .125, .65, .02], axis=1))])[0]; P = U[i]; ys = np.arange(.56, .80, .01)
            c = np.array([[(q.min() + q.max()) / 2 for q in P[abs(P[:, 1] - y) < .006][:, [0, 2]].T] for y in ys]); c = gaussian_filter1d(c, 2, axis=0, mode="nearest")
            s.arms[sg] = dict(id=i, ys=ys, c=c, hem={1: .530, -1: .524}[sg]); A = s.arms[sg]; A["th"], A["r"] = s.cyl(sg, P)
            k = {1: [(-180, 742), (-160, 739), (-140, 736), (-120, 730), (-100, 721), (-80, 711), (-60, 705), (-40, 700), (-20, 698), (0, 700), (20, 706), (40, 716), (60, 724), (80, 731), (100, 739), (120, 746), (140, 747), (160, 745), (180, 742)],
                 -1: [(-180, 733), (-160, 732), (-140, 729), (-120, 722), (-100, 713), (-80, 704), (-60, 698), (-40, 693), (-20, 690), (0, 690), (20, 694), (40, 703), (60, 712), (80, 718), (100, 724), (120, 730), (140, 735), (160, 736), (180, 733)]}[sg]
            t = np.arange(-180, 181, 6.); y0 = np.interp(t, *np.array(k, float).T) / 1000; cc = S.cc[i]; out = []
            for tt, yy in zip(t, y0):                                        # snap to the groove above the rolled cuff
                d = abs((A["th"] - tt + 180) % 360 - 180); q = (d < 7) & (abs(P[:, 1] - yy) < .007); w = cc[q] ** 3 * ss(.008, .002, abs(P[q, 1] - yy)) + 1e-6
                out.append((w * P[q, 1]).sum() / w.sum() if q.any() else yy)
            o = np.array(out); o[-1] = o[0] = (o[0] + o[-1]) / 2; A["cuff"] = (t, np.r_[gaussian_filter1d(o[:-1], 1.2, mode="wrap"), 0]); A["cuff"][1][-1] = A["cuff"][1][0]
        return s.arms[sg]

    def cyl(s, sg, P):
        A = s.arms[sg]; dx = P[:, 0] - np.interp(P[:, 1], A["ys"], A["c"][:, 0]); dz = P[:, 2] - np.interp(P[:, 1], A["ys"], A["c"][:, 1])
        return np.degrees(np.arctan2(dx * sg, dz)), np.hypot(dx, dz)

    # ---- masks -------------------------------------------------------------------------------------------------
    def loop(s, ids, corners=(), sig=.0022, reach=.006, inside=None, ok=None):
        """AA mask of the region enclosed by a groove loop. inside = seed vertex of the enclosed side."""
        S, U = s.S0, s.S.U; v = S.path(ids, ok=ok); o = []
        for q in v[:-1]:                                                      # erase out-and-back spurs
            if q in o[-40:]: o = o[:len(o) - o[::-1].index(q)]
            else: o.append(q)
        v = np.array(o + [o[0]]); P, T = resample(U[v], [U[c] for c in corners], sig)
        bar = np.zeros(S.n, bool); bar[v] = True; a, b = S.E.T; m = ~(bar[a] | bar[b])
        lab = connected_components(sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (S.n, S.n)), False)[1]
        sz = np.bincount(lab[~bar]); inn = (lab == (np.argsort(sz)[-2] if inside is None else lab[inside])).astype(float); inn[bar] = .5
        far = s.tex(inn); d, i = cKDTree(P).query(s.p, distance_upper_bound=reach); hit = np.isfinite(d); i = np.where(hit, i, 0)
        side = np.cross(s.nr, (T[i] + 0)); sg = ((s.p - P[i]) * side).sum(1)          # + = left of the travel direction
        g = hit & (d > .0025) & (abs(far - .5) > .45); f = np.sign((sg[g] * (far[g] - .5)).sum()) or 1
        near = hit & ((d < .0022) | (abs(far - .5) < .45)); sd = np.where(near, np.where(sg * f > 0, d, -d), np.where(far > .5, 1, -1))
        s.last = (d, P); return ss(-.0003, .0003, sd)

    def region(s, sel, aa=.0003):
        """AA texel mask of a face set; the edge runs along the crease edges between faces."""
        S = s.S; a, b = s.S0.faces()[:2]; q = s.S0.fe[sel[a] != sel[b]]
        if not len(q): return sel[s.f] * 1.
        A, B = S.U[q[:, 0]], S.U[q[:, 1]]; n = np.maximum(np.ceil(np.linalg.norm(B - A, axis=1) / .00025).astype(int), 1) + 1; i = np.repeat(np.arange(len(q)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); t = (k / (n[i] - 1))[:, None]
        d = cKDTree(A[i] * (1 - t) + B[i] * t).query(s.p, distance_upper_bound=.003)[0]; return ss(-aa, aa, np.where(sel[s.f], 1, -1) * np.minimum(d, 1))

    def tex(s, v): return (v[s.vi] * s.bc).sum(1)

    def raster(s):
        g = s.g; m = g.raster(RES); hit = np.zeros(len(g.F), bool); hit[m["fid"][m["mask"]]] = True; k = np.nonzero(~hit)[0]          # sub-texel faces get their centroid texel
        c = np.clip((g.UV[g.F[k]].mean(1) * RES - .5).round().astype(int), 0, RES - 1); q = ~m["mask"][c[:, 1], c[:, 0]]; k, c = k[q], c[q]
        m["mask"][c[:, 1], c[:, 0]] = True; m["fid"][c[:, 1], c[:, 0]] = k; m["pos"][c[:, 1], c[:, 0]] = g.P[g.F[k]].mean(1); m["nrm"][c[:, 1], c[:, 0]] = unit(g.N[g.F[k]].mean(1)); s.mask = m["mask"]; s.p, s.nr = m["pos"][s.mask].astype(float), m["nrm"][s.mask].astype(float); s.f = m["fid"][s.mask]
        s.vi = s.S.W[s.f]; A, B, C = (s.S.U[s.vi[:, k]] for k in range(3)); e1, e2, d = B - A, C - A, s.p - A
        a, b, c, u, v = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1), (d * e1).sum(1), (d * e2).sum(1); q = a * c - b * b + 1e-30
        y, z = (c * u - b * v) / q, (a * v - b * u) / q; s.bc = np.clip(np.stack([1 - y - z, y, z], 1), 0, 1)

    def paint(s):
        s.raster(); S, p, n = s.S0, s.p, s.nr; x, y, z = p.T; pk = S.pick; N = len(p)
        noarm = np.ones(S.n, bool); noarm[s.arm(1)["id"]] = noarm[s.arm(-1)["id"]] = False
        R, L, H = (lambda P: P[:, 0] < .080), (lambda P: P[:, 0] > -.070), (lambda P: noarm & (abs(P[:, 0]) < .1))
        # torso: V yoke -> armpit band -> back arch -> armpit band
        c = [pk(0, *q) for q in ((-34, 909), (-55, 883), (-4, 857), (45, 890), (24, 915))]
        r = [pk(90, *q, R) for q in ((-62, 900), (-50, 882), (-38, 877))] + [pk(180, -78, 880)]
        l = [pk(180, *q) for q in ((-50, 899), (-10, 911), (35, 895), (64, 868))] + [pk(270, *q, L) for q in ((-13, 866), (33, 873), (47, 892))]
        torso = s.loop(c + r + l, c, .003, inside=pk(0, 0, 800), ok=noarm); s.dt = s.last[0]
        wing = np.zeros(N)
        for front, back in (([(270, 68, 688), (270, 45, 723), (270, 22, 730)], [(180, 61, 728), (180, 38, 714), (180, 58, 738), (270, 22, 740), (270, 50, 726)]),
                            ([(90, -66, 672), (90, -50, 695), (90, -34, 709)], [(180, -68, 714), (180, -43, 704), (180, -65, 725), (90, -34, 719), (90, -55, 700)])):
            ids = [pk(*q, H) for q in front + back]; 
            wing = np.maximum(wing, s.loop(ids, (ids[0], ids[4]), .0016, ok=noarm))
        wing *= abs(x) > .03
        # shoes and gloves
        shoe = s.shoes(); glove, web = s.gloves(); lin, lweb = s.lining()
        black = torso * (1 - wing) * (y > .06); on = shoe["any"]; black = black * (1 - on)
        # stripe down the flanks and legs
        st, tone, edge = s.stripes(); st = st * black
        # eyes
        lens = np.zeros(N); rim = np.zeros(N)
        lf = S.grow([[S.hit(0, *q) for q in ((0, 1030), (0, 990), (-20, 1033), (30, 1030), (0, 1072), (-25, 1060), (32, 1056), (-30, 1035), (42, 1035), (-36, 1025), (45, 1022), (-20, 1060), (-12, 1048), (-27, 1065), (-25, 1057), (35, 1060), (20, 1045), (30, 1053), (38, 1058))],
                     [S.hit(0, *q) for q in ((-60, 960), (-50, 1040), (50, 1050), (0, 1095), (-33, 1075), (35, 1078), (-45, 1010), (51, 1010), (-41, 1050), (44, 1060), (-39, 1060))]], convex=.5)
        s.face = s.region(lf == 0)
        for e, seed, in_, out in (([(-34, 1056), (-15, 1044), (-8, 1030), (-10, 1017), (-20, 1013), (-31, 1021), (-37, 1040)], (-22, 1034), (-8, 1030), (-34, 1056)),
                                  ([(42, 1051), (25, 1041), (16, 1027), (17, 1014), (28, 1010), (42, 1019), (47, 1034)], (30, 1030), (16, 1027), (42, 1051))):
            m = s.loop([pk(0, *q) for q in e], sig=.0018) * (z > .04); d = s.last[0]; sd = 1 if seed[0] > 0 else -1
            cx = np.array(seed) / 1000; a = np.degrees(np.arctan2(y - cx[1], (x - cx[0]) * -sd))       # 0 = toward the nose, 90 = up
            wid = np.interp(a, [-180, -90, -40, 0, 30, 60, 90, 130, 165, 180], np.array([1.5, 1.5, 1.8, 2.5, 3.4, 4.8, 6.0, 6.2, 3.6, 1.5]) / 1000)
            face = s.face * (y > .995); rim = np.maximum(rim, ss(wid + .0004, wid - .0004, d) * (1 - m) * face); lens = np.maximum(lens, m * face)
        # ---- compose -------------------------------------------------------------------------------------------
        al = np.tile(WHITE, (N, 1)); ro = np.full(N, .50); h = np.zeros(N); em = np.zeros((N, 3))
        mix = lambda A, m, c: A + (np.asarray(c, float) - A) * (m[:, None] if np.ndim(A) > 1 else m)
        hx = s.hexmesh(.0036); bk = BLACK + np.outer(hx, [15, 15, 17]); al = mix(al, black, bk); ro = mix(ro, black, .40 + .16 * (1 - hx)); h += black * (1 - st) * hx * .00010
        sc = WHITE + (MAG - WHITE) * tone[:, None]; sc = mix(sc, edge, PURPLE); al = mix(al, st, sc); ro = mix(ro, st, .48)
        for m, w in ((glove, web), (lin, lweb)):
            al = mix(al, m, PINK); al = mix(al, m * w, WEB); ro = mix(ro, m, .52); h -= m * w * .00018
        em += (lin * (1 - lweb))[:, None] * PINK * .22 + (lin * lweb)[:, None] * WEB * .34
        al = mix(al, rim, RIM); ro = mix(ro, rim, .38); al = mix(al, lens, [250, 251, 254]); ro = mix(ro, lens, .22); em += lens[:, None] * 26
        for k, c, q in (("teal", TEAL, .75), ("white", SOLE, .62), ("sole", RUBBER, .8), ("line", RUBBER, .7)): al = mix(al, shoe[k], c); ro = mix(ro, shoe[k], q)
        s.put(al, ro, h, em, lin)

    def put(s, al, ro, h, em, lin):
        g, m = s.g, s.mask; full = lambda v: g.dilate(np.stack([s.grid(v[:, k]) for k in range(v.shape[1])], -1), m)
        g.set_image("albedo", full(al).clip(0, 255).round()); half = lambda a: a.reshape(RES // 2, 2, RES // 2, 2, 3).mean((1, 3)).clip(0, 255).round(); g.set_image("emissive", half(full(em)))
        o = g.image("orm").astype(float); o = o.repeat(RES // len(o), 0).repeat(RES // o.shape[1], 1); ao = o[..., 0][m] / 255; ao = .35 + .65 * ao; ao = ao + (np.maximum(ao, .8) - ao) * lin
        g.set_image("orm", half(full(np.stack([ao * 255, ro * 255, ro * 0], 1))))
        H = gaussian_filter(full(h[:, None])[..., 0], .5 * RES / 2048) / (.000636 * 2048 / RES); gy, gx = np.gradient(H); nn = unit(np.stack([-gx, gy, np.ones_like(gx)], -1))
        nn = unit(nn.reshape(RES // 2, 2, RES // 2, 2, 3).mean((1, 3))); g.set_image("normal", ((nn * .5 + .5) * 255).round().clip(0, 255))

    def grid(s, v): o = np.zeros(s.mask.shape); o[s.mask] = v; return o

    def hexmesh(s, pitch):
        """Fine hex mesh height (1 = thread, 0 = cell), projected from front/back and sides."""
        def hx(u, v):
            u, v = u / pitch, v / pitch; k = np.sqrt(3); best = np.full(len(u), 9.)
            for o in (0, .5):
                a, b = u - o, v / k - o; a, b = a - np.round(a), (b - np.round(b)) * k; aa, bb = abs(a), abs(b); best = np.minimum(best, np.maximum(aa, aa * .5 + bb * k / 2))
            return ss(.26, .44, best)
        w = ss(.62, .80, abs(s.nr[:, 0])); return hx(s.p[:, 0], s.p[:, 1]) * (1 - w) + hx(s.p[:, 2], s.p[:, 1]) * w

    def gloves(s):
        N = len(s.p); G, W = np.zeros(N), np.zeros(N)
        spk = {1: [[(735, -138), (680, -136), (640, -128), (600, -122), (530, -125)], [(710, -87), (650, -86), (600, -88), (530, -80)], [(700, -30), (680, -30), (650, -41), (610, -45), (590, -43), (565, -36), (530, -30)],
                   [(705, 18), (680, 19), (640, 15), (600, 12), (565, 20), (530, 21)], [(728, 73), (690, 76), (650, 76), (620, 70), (600, 65), (568, 66), (530, 60)],
                   [(748, 133), (690, 137), (652, 138), (625, 126), (610, 116), (570, 118), (530, 108)], [(745, 177), (690, 174), (650, 174), (620, 168), (590, 158), (560, 153), (530, 152)]],
               -1: [[(728, -120), (700, -118), (640, -110), (600, -107), (570, -108), (524, -115)], [(695, -70), (650, -66), (610, -70), (575, -72), (524, -75)], [(690, -13), (660, -17), (620, -27), (590, -27), (565, -23), (524, -23)],
                    [(695, 30), (650, 30), (600, 29), (570, 37), (524, 37)], [(720, 84), (670, 88), (640, 90), (610, 88), (565, 95), (524, 90)], [(735, 150), (700, 146), (650, 146), (620, 138), (590, 133), (560, 141), (524, 140)],
                    [(735, 195), (690, 191), (645, 190), (610, 183), (590, 177), (550, 170), (524, 168)]]}
        rings = {1: (.716, .680, .652, .624, .598, .567, .544), -1: (.707, .671, .643, .617, .592, .565, .540)}
        for sg in (1, -1):
            A = s.arm(sg); t = np.zeros(s.S.n); t[A["id"]] = 1; ina = (s.tex(t) > .5) & (s.p[:, 1] < .77); P = s.p[ina]; th, r = s.cyl(sg, P); y = P[:, 1]; nr = s.nr[ina]
            sd = np.interp(th, *A["cuff"]) - y                                 # below the cuff groove
            hem = A["hem"] - .0012 * np.ones(len(y)); palm = (P[:, 2] < .004); hem = hem + .005 * ss(.006, -.004, P[:, 2])
            thumb = ss(.029, .031, P[:, 2]) * ss({1: .1285, -1: .1335}[sg] + .0006, {1: .1285, -1: .1335}[sg] - .0006, P[:, 0] * sg) * ss(.5575, .5565, y + (P[:, 2] - .040) * -.45 - (.006 * ss(.040, .046, P[:, 2]) if sg < 0 else 0))
            low = np.minimum(sd, y - hem); g = ss(-.0004, .0004, low) * (1 - thumb)
            Y = np.array([np.interp(y, *(np.array(sorted(q), float).T * [[.001], [1]])) for q in spk[sg]]); D = (th - Y + 180) % 360 - 180   # signed angle to each spoke
            r_ = np.maximum(r, .012); ds = np.radians(abs(D)).min(0) * r_
            a = np.where(D >= 0, D, D + 360).min(0); b = np.where(D < 0, -D, 360 - D).min(0); f = a / (a + b + 1e-9); gap = np.radians(a + b) * r_
            bow = .32 * np.clip(gap, .008, .016) * (1 - (2 * f - 1) ** 2); dr = np.min([abs(y - (q - .002 + bow)) for q in rings[sg]], 0)
            line = lambda d, w: ss(w + .0003, w - .0003, d)
            wb = np.maximum.reduce([line(ds, .00065), line(dr, .00065) * (y < np.interp(th, *A["cuff"]) - .003), line(abs(low - .0014), .0008)]); G[ina], W[ina] = g, wb * g
        return G, W

    def lining(s):
        S, pk = s.S0, s.S0.pick; hd = lambda P: (P[:, 2] < .046) & (P[:, 1] > .915); bk = lambda P: (P[:, 2] < 0) & (P[:, 1] > .95)
        li = [S.hit(0, *q, hd) for q in ((-55, 970), (-40, 1000), (-52, 965), (-45, 955), (35, 968), (50, 1000), (55, 985), (40, 995), (-40, 940), (-31, 947), (31, 950), (-52, 1000), (58, 975), (-24, 940), (24, 945), (-38, 959), (-32, 963), (-46, 957), (40, 950), (-30, 961), (-26, 961), (40, 961), (46, 963), (-61, 966), (-59, 962), (-60, 972), (-57, 958))] + [S.hit(0, *q) for q in ((-58, 962), (-56, 964))] + [S.hit(0, *q) for q in ((-30, 941), (-24, 935), (-18, 930), (-35, 944), (26, 942))]
        li += [S.hit(0, *q, bk) for q in ((-15, 1040), (-40, 1040), (25, 1035), (-30, 1000), (-12, 1005), (10, 1000), (10, 985), (40, 990), (-12, 980), (-30, 975), (35, 965))]
        wh = [S.hit(0, *q) for q in ((0, 1030), (0, 990), (-20, 1033), (30, 1030), (0, 1075), (-60, 960), (55, 955), (-58, 1000), (55, 1000), (0, 945), (8, 960), (-12, 955), (-50, 1040), (50, 1050), (0, 1095), (-30, 929), (25, 929), (-33, 1075), (35, 1078), (-45, 1010), (49, 1010), (-60, 985), (57, 975), (0, 900), (-18, 950), (-20, 962), (18, 952), (20, 965), (-15, 940), (12, 940), (-20, 972))]
        wh += [S.hit(180, *q) for q in ((0, 1000), (30, 960), (-40, 960), (0, 1080))] + [S.hit(a, 0, q) for a in (90, 270) for q in (1000, 1050)]
        L = (S.grow([wh, li], convex=.3) == 1) & (S.fc[:, 1] > .912); m = s.region(L); lab0 = np.zeros(S.n); lab0[S.W[L]] = 1
        ln = [((-3, 1070), (-5, 1020), (-5, 994), (-5, 976)), ((-57, 1019), (-40, 1018), (-22, 1019), (-5, 1022)), ((-30, 1050), (-40, 1018), (-48, 1000), (-60, 981)), ((-22, 1018), (-21, 991)), ((-5, 994), (-21, 991), (-42, 984), (-62, 980)),
              ((-5, 1022), (23, 1008), (52, 1021)), ((46, 1052), (52, 1021), (58, 995), (62, 978)), ((23, 1008), (22, 992)), ((-5, 996), (22, 986)), ((24, 978), (55, 972))]
        fr = [((-42, 979), (-36, 968), (-57, 953)), ((-36, 968), (-25, 966)), ((55, 972), (52, 962), (36, 958)), ((-36, 952), (-22, 937), (-7, 922)), ((33, 957), (17, 939), (2, 923)), ((-56, 952), (-40, 938), (-16, 926)), ((52, 960), (32, 941), (12, 928))]
        fr = [((-42, 984), *fr[0][1:])] + fr[1:]; on = lambda P: lab0 > .5; free = [((-54, 1002), (-38, 1000), (-22, 1004)), ((24, 994), (41, 993), (56, 1000)), ((38, 1015), (41, 993), (42, 976)), ((-31, 1018), (-38, 1000), (-40, 984))]
        V = [S.path([pk(0, *q, on) for q in l], False) for l in ln + fr] + [S.path([pk(0, *q, on) for q in l], False, free=True) for l in free]
        Q = []
        for v in V:
            q = s.S.U[v]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.arange(0, L[-1], .0003); q = np.stack([np.interp(t, L, q[:, k]) for k in range(3)], 1); k = min(40, len(q) - 1); q = np.vstack([2 * q[0] - q[k:0:-1], q, 2 * q[-1] - q[-2:-k - 2:-1]]); Q.append(gaussian_filter1d(q, 10, axis=0)[k:-k])
        d = cKDTree(np.vstack(Q)).query(s.p, distance_upper_bound=.004)[0]; return m, ss(.0014, .0008, d)

    def stripes(s):
        S, U = s.S, s.S.U; x, y, z = s.p.T; N = len(x); st, tone, edge = np.zeros(N), np.zeros(N), np.zeros(N); X = np.array([1., 0, 0])
        nx = s.tex(S.blur(S.N[:, 0], 6)); noarm = np.ones(S.n, bool)
        for sg in (1, -1): noarm[s.arm(sg)["id"]] = False
        a, b = S.E.T; q = (U[:, 1] < .555) & (U[:, 1] > .085) & noarm; m = q[a] & q[b]; lab = connected_components(sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (S.n, S.n)), False)[1]
        for sg, ref in ((-1, (-.05, .5, .06)), (1, (.045, .5, .06))):
            i = np.nonzero(lab == lab[np.where(q, np.linalg.norm(U - ref, axis=1), 9).argmin()])[0]; P = U[i]; ylo = .095 if sg < 0 else .165
            ys = np.arange(.03 if sg < 0 else .10, .96, .01); C = []
            for yy in np.clip(ys, ylo, .87):
                if yy < .545: Q = P[abs(P[:, 1] - yy) < .007]; C.append([(Q[:, 0].min() + Q[:, 0].max()) / 2, yy, (Q[:, 2].min() + Q[:, 2].max()) / 2])
                else:
                    Q = U[(abs(U[:, 1] - yy) < .006) & noarm & (U[:, 0] * sg > 0) & (abs(U[:, 0]) < .1)]; e = Q[Q[:, 0] * sg > np.percentile(Q[:, 0] * sg, 88)]; mid = (Q[:, 2].min() + Q[:, 2].max()) / 2 + .004; C.append([.04 * sg, yy, mid + (np.median(e[:, 2]) - mid) * ss(.72, .79, yy)])
            C = np.array(C); h = (ys > .545) & (ys < .72); C[h, 2] = np.interp(ys[h], ys[~h], C[~h, 2]); k = ys < ylo; k2 = ys > .87; sl = (C[np.sum(k) + 4] - C[np.sum(k)]) / (ys[4] - ys[0]); C[k] = C[np.sum(k)] + sl * (ys[k] - ylo)[:, None]; C[k2, 1] = ys[k2]
            C = gaussian_filter1d(C, 2.6, axis=0, mode="nearest"); T = unit(np.gradient(C, axis=0)); ip = lambda A, t: np.stack([np.interp(t, np.arange(len(C)), A[:, k]) for k in range(3)], 1)
            t = np.interp(y, ys, np.arange(len(ys)))
            if sg > 0: t = np.where(y < .43, cKDTree(C[:36]).query(s.p)[1].astype(float), t)
            stp = np.linalg.norm(np.gradient(C, axis=0), axis=1)
            for _ in range(4): t = np.clip(t + ((s.p - ip(C, t)) * ip(T, t)).sum(1) / np.interp(t, np.arange(len(C)), stp), 0, len(C) - 1)
            c0, T0 = ip(C, t), ip(T, t); B = unit(np.cross(X, T0)); d = s.p - c0; hi = ss(.43, .52, y); w = (d * B).sum(1) * (1 - hi) + np.arctan2(z - np.interp(y, ys, C[:, 2]), np.maximum(x * sg, .001)) * .08 * hi; t = t * (1 - hi) + np.interp(y, ys, np.arange(len(ys))) * hi; c0 = ip(C, t); w = w - .004 * ss(.2, .5, c0[:, 1]); arc = np.interp(t, np.arange(len(C)), np.cumsum(stp)); lat = d[:, 0] * sg; yc = c0[:, 1]
            leg = np.zeros(S.n); leg[i] = 1; leg = s.tex(leg) > .5; up = (y > .54) & (x * sg > .036)
            hwo = np.interp(yc, [.08, .2, .36, .52, .62, .70, .76, .80, .87], [.0075, .0095, .0125, .019, .021, .017, .012, .010, .011]); hwi = np.interp(yc, [.08, .2, .36, .46, .54], [.006, .008, .0105, .013, .002])
            for on, hw in (((leg | up) & (lat > 0), hwo), (leg & (lat < 0) & (y < .553), hwi)):
                v = abs(w) / hw; m = ss(hw + .0005, hw - .0005, abs(w)) * on * np.where(y < .5, ss(0, .06, abs(nx) - .40 - .32 * ss(.05, .03, abs(y - .40)) * (sg > 0)), 1); g = .0042; A_, B_ = arc / g, w / g; k = 9.
                for o in (0, .5): a_, b_ = A_ - o, B_ - o; k = np.minimum(k, np.hypot(a_ - np.round(a_), b_ - np.round(b_)))
                rad = np.interp(v, [0, .18, .8, .95], [.0, .16, .47, .80]); dot = ss(rad + .10, rad - .10, k) * (rad > .02); ed = ss(hw - .0024, hw - .0016, abs(w))
                up_ = m > st; st = np.where(up_, m, st); tone = np.where(up_, dot, tone); edge = np.where(up_, ed, edge)
        return st, tone, edge

    def shoes(s):
        S, U = s.S, s.S.U; N = len(s.p); O = {k: np.zeros(N) for k in ("any", "teal", "white", "sole", "line")}; pk = S.pick
        for foot in (0, 1):
            roi = (U[:, 1] < .115) & (U[:, 2] > -.06) if foot == 0 else (U[:, 1] < .215) & (U[:, 2] < -.13); s.foot(foot, roi, O)
        return O

    def foot(s, k, roi, O):
        """Grow teal / lace / toecap / sidewall / leg from seeds; laces are found by their height over the smoothed shoe."""
        S, U, pk = s.S, s.S.U, s.S.pick; ck = lambda P: roi
        S = s.S0; i = np.nonzero(roi)[0]; ar = np.zeros(S.n); tri = U[S.W]; A = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        for q in range(3): np.add.at(ar, S.W[:, q], A)
        ht = np.zeros(S.n)
        for v, nb in zip(i, cKDTree(U[i]).query_ball_point(U[i], .006)): nb = i[nb]; nb = nb[S.N[nb] @ S.N[v] > -.2]; ht[v] = (U[v] - (U[nb] * ar[nb, None]).sum(0) / ar[nb].sum()) @ S.N[v]
        if k == 0:
            axis = np.array([[.012, .034, .092], [.018, .055, .068], [.023, .074, .050], [.026, .082, .045]]); tail = [(0, 42, 50), (0, 41, 60), (0, 13, 60), (0, 46, 75), (0, 7, 75), (0, 24, 77), (40, 0, 48), (40, 5, 75), (320, 36, 60)]
            teal = [(0, 40, 26), (0, 20, 90), (0, 38, 90), (40, 20, 50), (40, 10, 80), (40, 20, 75), (40, -25, 38), (40, -40, 25), (90, 0, 60), (90, 5, 40), (180, -20, 60), (180, -20, 84), (270, 0, 60), (270, 20, 40), (320, 20, 65), (320, 30, 40), (320, 60, 23), (320, 35, 86), (90, 0, 86), (270, -5, 84), (0, 22, 90), (40, -5, 90), (320, 38, 92), (320, 20, 80), (320, 12, 80), (40, 20, 87), (40, 8, 88)]
            cap = [(0, 12, 22), (0, -2, 20), (0, 26, 20), (0, 12, 30)]; side = [(0, 12, 8), (0, -5, 8), (0, 33, 8), (40, 0, 12), (40, 35, 28), (320, 40, 10), (320, 15, 28), (90, -20, 15), (180, -20, 27), (270, 0, 25), (270, 40, 8)]
            leg = [(0, 20, 106), (180, -20, 106), (90, 0, 106), (270, 0, 106), (40, 5, 98), (40, 10, 97), (320, 25, 98), (0, 20, 98), (180, -20, 98)]
        else:
            axis = np.array([[-.022, .068, -.215], [-.019, .092, -.205], [-.016, .115, -.195], [-.014, .132, -.186]]); tail = [(0, -40, 120), (0, -30, 125), (0, -32, 136), (60, 190, 127), (60, 155, 136), (60, 185, 136), (310, -200, 119), (310, -190, 122), (310, -172, 137)]
            teal = [(0, -40, 100), (0, -45, 140), (0, -30, 150), (0, -22, 155), (60, 170, 155), (60, 195, 150), (60, 205, 110), (60, 200, 90), (60, 190, 160), (310, -205, 130), (310, -195, 100), (310, -190, 150), (310, -185, 165), (310, -210, 160), (0, -40, 80), (180, 20, 172), (180, 12, 165), (0, -42, 85), (0, -43, 72), (0, -41, 63), (310, -200, 80), (310, -196, 66), (60, 165, 158), (60, 206, 150), (60, 207, 130), (60, 204, 165), (60, 210, 115), (60, 197, 66), (0, -12, 66), (90, 220, 130), (270, -220, 130)]
            cap = [(0, -28, 40), (0, -25, 50), (0, -15, 50), (0, -35, 42), (60, 185, 52)]; side = [(0, -53, 90), (0, -58, 140), (0, -45, 40), (60, 222, 100), (60, 221, 140), (310, -225, 120), (310, -232, 160), (0, -30, 32), (90, 255, 110), (270, -245, 110)]
            leg = [(60, 170, 175), (60, 165, 168), (310, -170, 185), (310, -172, 172), (180, 5, 205), (180, 15, 190), (180, 10, 185), (90, 190, 190), (0, -25, 168)]
        d = np.min([np.linalg.norm(U - (a * (1 - t) + b * t), axis=1) for a, b in zip(axis, axis[1:]) for t in np.linspace(0, 1, 6)], 0)
        ok = roi[S.W].all(1); P = lambda Q: np.array([S.hit(*q, lambda c: ok) for q in Q]); av = lambda v: v[S.W].mean(1)
        S.faces(); fy, d, ht = S.fc[:, 1], av(d), av(ht); lace = np.nonzero(ok & (d < .021 + .007 * ((k == 1) & (S.fc[:, 0] > -.012))) & (fy < (.083 if k == 0 else .143)) & (ht > np.where(fy > (.072 if k == 0 else .143), .0009, .0005)) & ((S.fc[:, 2] > .036) | (k == 1)))[0]; low = np.nonzero(ok & (d < .019) & (fy > (.037 if k == 0 else .064)) & (ht < -.0002))[0]; legv = np.nonzero(ok & ((fy > .0955) if k == 0 else (fy > .19) & (S.fc[:, 2] > -.205)))[0]
        capv = P(cap); tl = P(tail); lab = S.grow([np.r_[P(teal), low], np.r_[lace, tl], capv, P(side), np.r_[P(leg), legv]], ok=ok, cap={1: .0001})
        dn = np.array([.041, -.987, -.154]) if k == 0 else np.array([-.502, -.215, -.838]); sole = ok & (lab == 3) & (S.fn @ dn > .8)
        shoe = s.region(ok & (lab != 4)); O["any"] = np.maximum(O["any"], shoe); w = s.region(ok & np.isin(lab, (1, 2, 3)))
        O["teal"] = np.maximum(O["teal"], shoe); O["white"] = np.maximum(O["white"], w); O["sole"] = np.maximum(O["sole"], s.region(sole))


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else None
    if not src:
        src = tempfile.mktemp(suffix=".glb"); Path(src).write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show", BASE]))
    P = Painter(src); P.geometry(); P.paint(); P.g.save(sys.argv[2] if len(sys.argv) > 2 else ROOT / "models/spider-gwen.glb")
