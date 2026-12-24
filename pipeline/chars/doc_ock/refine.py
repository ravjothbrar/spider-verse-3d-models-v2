#!/usr/bin/env python3
"""In-place refinement of models/doc_ock.glb: crease-locked part segmentation, small geometry repairs, full repaint.
Topology and UVs are untouched.   python3 pipeline/chars/doc_ock/refine.py [input.glb] [output.glb]
Default input is the committed GLB (git show bb14404:models/doc_ock.glb). Units are metres, Y up, +Z front."""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.optimize import linprog
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import ConvexHull, cKDTree
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "pipeline"))
from glbio import GLB, unit

BASE = "bb14404:models/doc_ock.glb"
RES = 4096                                      # albedo / normal atlas; ORM and emissive are stored at half size
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)
LAB = ["coat", "lining", "trouser", "turtle", "vest", "harness", "glove", "boot", "hair", "skin", "glasses", "tent"]
L = {k: i for i, k in enumerate(LAB)}

# 900 px pick views: az, look-at y, vertical extent, x, elevation, z
VIEW = dict(front=(0, .65, .34, .05), f40=(40, .65, .34, .03, 0, .05), neckL=(60, .77, .18, 0, 0, .13), neckR=(300, .77, .18, 0, 0, .13), back=(180, .80, .2, .07),
            face=(0, .80, .16, .07), gR0=(0, .46, .16, -.19), gR90=(270, .46, .16, 0, 0, .16), gR180=(180, .46, .16, -.19), gRi=(90, .46, .16, 0, 0, .16), gL0=(0, .48, .16, .2),
            gL90=(90, .48, .16, 0, 0, .03), gL180=(180, .48, .16, .2), bL=(20, .06, .3, -.05, 0, .15), bR=(100, .06, .3), bbk=(200, .06, .35), legs=(0, .28, .5), low=(0, .2, .4, .02, -35),
            sideL=(90, .4, .6), sideR=(270, .4, .6), hub=(180, .56, .24, .02, 0, -.1), hubup=(180, .56, .24, .02, 45, -.1), hubL=(90, .56, .24, 0, 0, -.05), hubR=(270, .56, .24, 0, 0, -.05),
            hubdn=(180, .56, .24, .02, -40, -.1), UL=(0, .9115, .12, -.12, 0, .15), UR=(0, .79, .12, .28, 0, .05), LL=(0, .263, .12, -.32, 0, .08), LR=(0, .303, .12, .36, 0, .05))
# seed strokes "view part x,y-x,y ..." in pick-view pixels; everything between them follows the sculpted creases
STROKES = """face skin 260,250-650,180 400,250-640,300 250,680-400,780 620,650-660,750 490,480-490,720 480,300-490,390 160,250-200,320 740,240-760,330 300,200-330,205 485,125 200,350-420,370 570,370-750,360 400,860-600,860 400,600 590,600 300,190-330,205 260,185 230,215 530,170-620,160 440,150-400,170
face glasses 160,500-400,500 570,500-850,500 200,400-300,374-390,400 600,410-700,390-800,392 440,430-560,436 118,300-118,450 830,320-855,440 250,580 700,590
face hair 160,100 330,60 600,80 700,120 800,100-790,160 780,180 230,190 60,260 140,40-150,170 340,100-380,40 520,90-590,70 735,150-745,110
neckL glasses 270,265-460,150 170,240-240,320 70,240-60,280-110,320
neckL skin 620,140-640,180 610,260 580,180-590,280 600,130 320,150-480,160 500,500-600,540 420,580-500,570 600,330-600,420 200,180 300,400-500,350 300,600 530,520 570,330-590,380 530,460-580,470 380,265-475,220 340,295-430,330 480,250 619,450
neckL hair 640,60 700,120-740,200 660,300 560,60 400,90-300,85 690,60 665,240 700,270
neckL turtle 380,640-560,560 400,700-600,700 400,625 735,360-700,440-640,530 560,590 700,330-690,420-640,490 720,330-660,510 600,560 731,386-707,466-675,562-611,530
neckL vest 765,560-740,680 270,800-320,880 270,650-240,760 190,720-190,860 660,800-700,880 780,450-800,600 800,620-790,700
neckL coat 850,400-850,700 150,800-130,860 780,850 100,650
neckR skin 650,190 700,230-700,300 640,180 720,190 750,220 750,280-850,400 660,220-690,200 690,180 740,350-800,450 820,500
neckR glasses 825,213-890,255
neckR hair 600,240-560,280 560,150 620,200 760,170 600,290 620,240 520,250 600,160-700,178-780,185
neckR turtle 620,330-760,520 800,600
neckR coat 500,310-450,345 560,320-600,370 620,430-740,730 690,480-760,640 450,380-540,430 400,420 820,760-810,850
back coat 300,480-620,470 400,540-640,540 260,520
back hair 330,400-600,400 300,430-340,450
front vest 376,60-385,180 412,170-425,225 410,270-440,480 470,310-430,520 405,350-405,600 380,200-390,330 625,250-645,500-660,640 615,130-625,190 620,240 640,300 446,398-440,420
front coat 300,300-370,450-388,610 330,250 270,300 240,150-340,100 370,700-310,850 660,150-720,220 690,300-710,500-720,800 660,720-670,880 640,800 333,40
front turtle 440,250-580,250 450,420-610,420 430,610-620,600 500,180-500,640 590,300-600,400 400,90-430,120 450,560 560,520-620,520
front harness 400,680-600,665-625,630 370,730-600,720 360,780-600,770 340,840-600,830 320,890-590,880
f40 vest 430,250-450,450-500,640 460,130-490,210 470,300 215,300-190,500 250,310-200,560 420,240
f40 coat 560,150-610,220 540,300-520,500-580,700 620,250 500,340-510,450 530,120 130,300-150,500 560,880 500,260
f40 turtle 280,500-400,500 230,610-370,600 300,400-390,400 240,570
f40 harness 200,650-480,640 200,750-520,740 200,840-530,830 200,700-500,690 220,880-480,880 510,850
gRi harness 650,90-880,50
gRi coat 380,150 420,230 250,60-290,280
gRi trouser 320,360-320,470 420,370 472,250-490,320 530,240 700,260-890,195
gR0 glove 250,500-260,800 300,340-450,320-700,330 350,500 450,450 720,400-830,600 850,500-870,620 330,800 650,440 280,340
gR0 coat 320,250-750,200 300,280 780,280 790,200 600,240 500,265
gR90 coat 240,150-270,360 400,260-600,250-720,250 330,330 200,240 280,420 450,300
gR90 glove 450,380-450,800 580,350-560,800 690,350-700,600 800,450-800,850 760,400 400,430
gR180 coat 300,380-350,420-480,410 330,350-500,340 520,380 290,340
gR180 glove 320,460-280,520 290,470 450,460-520,450 480,550 530,550 440,520 545,500
gL0 coat 320,330-480,420 480,470 400,380-530,310 560,200-640,220 400,280 300,350
gL0 glove 530,370-620,330 690,250-670,380 650,500 760,350-850,440 520,440 740,550-620,580 800,330-860,390
gL90 glove 200,350-600,320 250,520-650,480 350,650-650,650 700,200-720,400 780,250-760,500 260,120-500,90 650,120 450,750 230,180
gL180 glove 130,360-270,520 200,310 110,440 230,560 300,500 100,400
gL180 coat 260,260-330,420-420,470 470,340 490,420 300,290 440,330 560,390 250,290
bL boot 60,620-200,630 100,570 160,480 230,500-235,600 140,440
bR boot 30,625-200,635 320,602 370,590 198,433 300,450 380,450
bbk boot 120,558-270,560 210,420-270,430 840,570-890,580 850,460
bbk trouser 230,340 170,412 850,400 800,350
bL trouser 130,400-280,420 150,200
bR trouser 200,400-370,390 30,430-130,430 370,300
low boot 700,800-620,780 750,740-850,760 30,630 650,680 20,500 30,430
low trouser 820,80-820,250 640,640-740,620 50,350 10,390
low lining 250,150-250,780 100,700-400,830 500,650-470,800 560,600-550,810 210,400 620,250 400,300 500,250 60,780 520,840-580,840 340,60 400,550-380,720 440,500-430,680
bL lining 340,250-780,250 480,330 750,330 380,360 560,370
legs trouser 780,350-790,480-770,650 240,350 760,280 660,60 420,60
sideL trouser 250,470-230,620 310,620 330,790 280,700 310,520 350,700
legs coat 330,50-250,200 180,350-50,700 690,60
hub tent 290,390-540,440 600,480-680,500 480,370 560,430
hubR tent 330,450-450,430 520,560-560,700 600,550-620,650 560,400-650,480 400,600-400,720 450,560-500,600 450,700-350,720 580,650-600,620 530,700 620,560
hubup tent 400,250-540,380 600,370-660,320 360,280 440,180-520,160
hubdn tent 480,550 560,700-620,830 400,680-460,680 530,680 600,740-600,860 530,640-540,760 640,860
hubL tent 430,380-570,390 440,600-520,700 480,720
hubdn coat 300,760-150,750 100,760
bR coat 450,100-480,200
hub coat 290,320-292,440 300,330-310,440 425,320 275,340"""
CORES = dict(UL=(-.1264, .9115, .1517), UR=(.2723, .7903, .0517), LL=(-.3266, .2630, .0823), LR=(.3610, .3034, .0513))
HUB = dict(UL=(473, 455, 9.8, 118), UR=(460, 495, 11., 122), LL=(437, 478, 12.4, 128), LR=(510, 345, 12.4, 130))      # lens centre in the claw view, lens radius mm, ring px
LENS = ((.0532, .7960, .0138, .0110, 4.5), (.0914, .7953, .0142, .0110, -3.5))      # outer rim ellipses: centre, radii, tilt
TUBE = dict(UL=[(.015, .565, -.088), (-.020, .585, -.068), (-.068, .618, -.048), (-.120, .662, -.020), (-.162, .708, .008), (-.192, .758, .032), (-.206, .812, .052), (-.202, .862, .078), (-.175, .908, .106), (-.142, .916, .138)],
            LL=[(.010, .555, -.095), (-.028, .510, -.118), (-.068, .460, -.170), (-.115, .405, -.220), (-.165, .348, -.258), (-.215, .290, -.278), (-.260, .232, -.268), (-.298, .194, -.210), (-.320, .188, -.125), (-.335, .205, -.035), (-.334, .236, .035)],
            LR=[(.028, .560, -.095), (.048, .518, -.128), (.072, .465, -.205), (.105, .408, -.265), (.150, .352, -.300), (.205, .298, -.308), (.260, .252, -.282), (.312, .228, -.215), (.352, .232, -.125), (.368, .252, -.035), (.366, .282, .022)])
BUTTONS = dict(front=[(250, 553), (183, 757), (127, 888)], f40=[(635, 520), (640, 690), (660, 860)], legs=[(292, 70), (225, 205)], gL180=[(472, 342)], sideR=[(680, 270), (755, 250)])


def resamp(P, step=.002):
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.arange(0, l[-1], step); return np.stack([np.interp(t, l, P[:, k]) for k in range(3)], 1)


class Mesh:
    """Welded face graph with crease costs."""
    def __init__(s, g):
        s.g = g; s.W = W = g.weld[g.F]; s.U = U = g.U.astype(float); n = s.n = len(W)
        e = np.sort(np.vstack([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), 1); f = np.tile(np.arange(n), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, f = e[o], f[o]
        s.fe, a, b = e[::2], f[::2], f[1::2]; t = U[W]; s.fc = t.mean(1); s.fn = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
        d = s.fc[b] - s.fc[a]; l = np.linalg.norm(d, axis=1) + 1e-9; x = np.maximum(np.arccos(np.clip((s.fn[a] * s.fn[b]).sum(1), -1, 1)) - l / .012, 0); c = (d * s.fn[a]).sum(1) > 0
        s.a, s.b, s.l, s.cv, s.cx = a, b, l, x * c, x * ~c; s.E = np.unique(e, axis=0)

    def graph(s, w): return sp.coo_matrix((np.r_[w, w], (np.r_[s.a, s.b], np.r_[s.b, s.a])), (s.n, s.n)).tocsr()

    def near(s, G, q): return dijkstra(G, indices=np.nonzero(q)[0], min_only=True) if q.any() else np.full(s.n, 9.)

    def grow(s, seeds): G = s.graph(.03 * s.l + .02 * s.cv + .01 * s.cx + 1e-7); return np.stack([s.near(G, q) for q in seeds]).argmin(0)

    def erode(s, lab, r): d = lab[s.a] != lab[s.b]; q = np.zeros(s.n, bool); q[s.a[d]] = q[s.b[d]] = True; return s.near(s.graph(s.l), q) > r

    def clean(s, lab, n=25):
        for _ in range(3):
            k = lab[s.a] == lab[s.b]; c = connected_components(sp.coo_matrix((np.ones(k.sum()), (s.a[k], s.b[k])), (s.n, s.n)), False)[1]; small = np.bincount(c)[c] < n
            G = s.graph(s.l); lab = np.where(small, np.stack([s.near(G, (lab == i) & ~small) for i in range(len(LAB))]).argmin(0), lab)
        return lab

    @staticmethod
    def project(view, p):
        """Pick-view pixel coordinates of points."""
        v = list(VIEW[view]) + [0] * 6; az, yc, h, xc, el, zc = v[:6]; A, E = np.radians(az), np.radians(el); f = np.array([np.sin(A) * np.cos(E), np.sin(E), np.cos(A) * np.cos(E)]); r = np.array([np.cos(A), 0, -np.sin(A)]); u = np.cross(f, r)
        D = h / 2 / np.tan(np.radians(10)); Q = p - [xc, yc, zc]; k = 900 / h * D / (D - Q @ f); return 449.5 + (Q @ r) * k, 449.5 - (Q @ u) * k

    def cast(s, view, px):
        """Front-most face and hit point under pixels of a 900 px pick view (-1 = background)."""
        v = list(VIEW[view]) + [0] * 6; az, yc, h, xc, el, zc = v[:6]; A, E = np.radians(az), np.radians(el); f = np.array([np.sin(A) * np.cos(E), np.sin(E), np.cos(A) * np.cos(E)]); r = np.array([np.cos(A), 0, -np.sin(A)]); u = np.cross(f, r)
        D = h / 2 / np.tan(np.radians(10)); Q = s.U - [xc, yc, zc]; d = D - Q @ f; k = 900 / h * D / d; P = np.stack([449.5 + (Q @ r) * k, 449.5 - (Q @ u) * k], 1)[s.W]; iz = (1 / d)[s.W]; ok = (iz > 0).all(1) & (s.fn @ f > -.5)
        lo, hi = P.min(1), P.max(1); F, H = [], []
        for x, y in px:
            i = np.nonzero(ok & (lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= y) & (hi[:, 1] >= y))[0]; t = P[i] - [x, y]; c = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            w = np.stack([c(t[:, 1], t[:, 2]), c(t[:, 2], t[:, 0]), c(t[:, 0], t[:, 1])], 1); q = (w < 0).all(1); i, w = i[q], w[q]
            if not len(i): F.append(-1); H.append([9, 9, 9]); continue
            w = w / w.sum(1, keepdims=True); z = (w * iz[i]).sum(1); j = z.argmax(); p = w[j] * iz[i[j]]; F.append(i[j]); H.append(p / p.sum() @ s.U[s.W[i[j]]])
        return np.array(F), np.array(H)


class DocOck:
    def __init__(s, src): s.g = GLB(src); s.m = Mesh(s.g); s.al0, s.orm0, s.nm0 = (s.g.image(k) for k in ("albedo", "orm", "normal"))

    # ---- segmentation -------------------------------------------------------------------------------------------
    def rough(s):
        """Coarse part guess from the old paint, only trusted far away from its borders."""
        g, m, S = s.g, s.m, len(s.al0); q = (np.einsum("kj,fjc->fkc", np.array([[2, 2, 2], [4, 1, 1], [1, 4, 1], [1, 1, 4]]) / 6, g.UV[g.F]) * S).astype(int).clip(0, S - 1)
        R, G, B = np.median(s.al0[q[..., 1], q[..., 0]].astype(float), 1).T; me = s.orm0[q[..., 1], q[..., 0], 2].mean(1); x, y, z = m.fc.T; o = np.full(m.n, L["trouser"])
        o[y > .51] = L["turtle"]; o[(y > .775) & (abs(x - .07) < .08) & (z > .03)] = L["hair"]; br = R - B > 18; o[br] = L["lining"]; o[br & (y < .075)] = L["boot"]
        o[G > R + 1.5] = L["coat"]; o[(R > 100) & (me < 100)] = L["skin"]; o[me > 110] = L["tent"]; return o

    def segment(s):
        m = s.m; x, y, z = m.fc.T; r = s.rough(); c = connected_components(sp.coo_matrix((np.ones(len(m.E)), m.E.T), (len(m.U),) * 2), False)[1]; s.free = c == np.bincount(c).argmin(); free = s.free[m.W[:, 0]]
        S = {k: np.zeros(m.n, bool) for k in LAB}; near, dt = np.zeros(m.n, bool), np.full(m.n, 9.)
        N = np.zeros_like(m.U); N[s.g.weld] = s.g.N; s.axis = {}
        for k, P in TUBE.items():
            P = s.centerline(P, ~s.free, N); s.axis[k] = P; d, i = cKDTree(P).query(m.fc); dt = np.minimum(dt, d); near |= (d < .034) & (d > .017) & ((unit(m.fc - P[i]) * m.fn).sum(1) > .2) & (i > 6)
            near |= (np.linalg.norm(m.fc - CORES[k], axis=1) < .12) & {"UL": (x < -.03) & (z > .09) & (y > .8), "LL": x < -.2, "LR": x > .215}[k] & (r == L["tent"]) & m.erode(r, .006)
        S["tent"] = near | free; e = m.erode(r, .025); out = ~near & (dt > .045) & ~free & (y > .1) & (np.linalg.norm(m.fc - [0, .53, -.08], axis=1) > .095)
        keep = ((y > .725) & (abs(x - .07) < .09) & (z > .03)) | (((x < -.14) | (x > .16)) & (y > .40) & (y < .53) & (z > -.02)) | ((z > .08) & (x > -.03) & (x < .15) & (y > .48)) \
            | ((x > .06) & (x < .2) & (z > .03) & (y < .42)) | ((m.fn[:, 2] > .2) & (z < .02) & (y < .46) & (abs(x) < .2))
        S["coat"] = e & (r == L["coat"]) & out & ~keep; S["trouser"] = e & (r == L["trouser"]) & out & (y < .47); S["boot"] = e & (r == L["boot"]) & (y < .06)
        S["hair"] = (r == L["hair"]) & m.erode(r, .004) & ((y > .838) | (z < .11) & (y > .80)); hits = {k: np.zeros(m.n, bool) for k in LAB}
        for ln in STROKES.split("\n"):
            v, k, *st = ln.split(); px = []
            for q in st:
                q = [np.array(p.split(","), float) for p in q.split("-")]; px.append(q[0])
                for a, b in zip(q, q[1:]): n = max(int(np.hypot(*(b - a)) / 8), 1); px += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
            f = m.cast(v, np.array(px) + .5)[0]; hits[k][f[f >= 0]] = True
        hits["coat"] &= ~(hits["skin"] | hits["tent"]); anyhit = np.any(list(hits.values()), 0)
        for k in LAB: S[k] = (S[k] & ~anyhit) | hits[k]
        s.lab = m.clean(m.grow([S[k] for k in LAB])); c = m.U[m.W].mean(1); s.lab[(s.lab == L["trouser"]) & (c[:, 0] > .22)] = L["tent"]; print("parts", {k: int((s.lab == i).sum()) for i, k in enumerate(LAB)})

    # ---- geometry -----------------------------------------------------------------------------------------------
    def centerline(s, P, sel, N, it=12):
        """Least-squares circle centres along a tube."""
        P = resamp(np.array(P, float)); U, N = s.m.U[sel], N[sel]
        for _ in range(it):
            T = unit(np.gradient(P, axis=0)); Q = P.copy()
            for i in range(len(P)):
                d = U - P[i]; h = d @ T[i]; r = d - h[:, None] * T[i]; rl = np.linalg.norm(r, axis=1); q = (abs(h) < .007) & (rl < .036) & ((N * r).sum(1) > .4 * rl)
                if q.sum() < 8: continue
                e1 = unit(np.cross(T[i], [.3, .8, .5])); e2 = np.cross(T[i], e1); x, y = r[q] @ e1, r[q] @ e2
                if len(np.unique(((np.arctan2(y, x) + np.pi) / (np.pi / 4)).astype(int) % 8)) < 5: continue
                c = np.linalg.lstsq(np.c_[x, y, np.ones(len(x))], x * x + y * y, rcond=None)[0][:2] / 2; Q[i] = P[i] + (c[0] * e1 + c[1] * e2) * min(1, .006 / (np.hypot(*c) + 1e-9))
            P = resamp(gaussian_filter1d(Q, 4, axis=0, mode="nearest"))
        return P

    def cot(s, U, lo=.03):
        """Clamped cotangent weights: smoothing keeps the texture evenly spread."""
        W, P, I, J, C = s.m.W, U[s.m.W], [], [], []
        for k in range(3):
            x, y = P[:, (k + 1) % 3] - P[:, k], P[:, (k + 2) % 3] - P[:, k]; c = ((x * y).sum(1) / np.maximum(np.linalg.norm(np.cross(x, y), axis=1), 1e-12)).clip(lo, 4); I += [W[:, (k + 1) % 3], W[:, (k + 2) % 3]]; J += [W[:, (k + 2) % 3], W[:, (k + 1) % 3]]; C += [c, c]
        return sp.coo_matrix((np.concatenate(C), (np.concatenate(I), np.concatenate(J))), (len(U),) * 2).tocsr()

    def geometry(s):
        """Attach the free upper tentacle to the back hub; even out the waist bands."""
        m, g = s.m, s.g; U = m.U.copy(); N = np.zeros_like(U); N[g.weld] = g.N; a, b = m.E.T; w = np.linalg.norm(U[a] - U[b], axis=1); G = sp.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (len(U),) * 2).tocsr()
        fr = np.nonzero(s.free)[0]; tip = fr[np.linalg.norm(U[fr] - [.030, .600, -.157], axis=1).argmin()]; d = dijkstra(G, indices=tip); dc = d[fr[np.linalg.norm(U[fr] - CORES["UR"], axis=1).argmin()]]
        P = s.centerline([U[tip]] + [U[s.free & (abs(d - t) < .006)].mean(0) for t in np.arange(.02, dc - .05, .012)], s.free, N)
        P = np.vstack([U[tip], P]); P = resamp(P); arc = np.arange(len(P)) * .002; i = cKDTree(P).query(U[fr])[1]; t = arc[i]
        c = P[i]; r = U[fr] - c; k = np.interp(t, [0, .004, .012, .03, .06, .09], [1.0, 1.6, 1.6, 1.42, 1.15, 1.0]); f = 1 - t / .46; f = np.where(t < .46, f * f * (3 - 2 * f) * .5 + f * .5, 0)
        s.axis["UR"] = P + np.where(arc < .46, (lambda f: f * f * (3 - 2 * f) * .5 + f * .5)(1 - arc / .46), 0)[:, None] * np.array([-.004, -.012, .125]); U[fr] = c + r * k[:, None] + f[:, None] * np.array([-.004, -.012, .125])
        gl = np.setdiff1d(m.W[s.lab == L["glasses"]], m.W[s.lab != L["glasses"]])                          # round the rims
        for cx, cy, ra, rb, deg in LENS:
            t = np.radians(deg); R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); v = (U[gl, :2] - [cx, cy]) @ R.T / [ra, rb]; q = np.hypot(*v.T); k = np.nonzero((q < 1.2) & (U[gl, 2] > .211))[0]; an = np.arctan2(v[k, 1], v[k, 0])
            h = ConvexHull(v[k]); hr = (-h.equations[:, 2] / np.maximum(np.stack([np.cos(an), np.sin(an)], 1) @ h.equations[:, :2].T, 1e-6)).min(1); print("rim", len(k), "hull radius", hr.min().round(2), hr.max().round(2)); U[gl[k], :2] = (v[k] / hr[:, None] * [ra, rb]) @ R + [cx, cy]
        gz, ot = np.unique(m.W[s.lab == L["glasses"]]), np.setdiff1d(m.W[s.lab != L["glasses"]], m.W[s.lab == L["glasses"]]); ot = ot[U[ot, 2] > .15]        # nothing may poke through a lens
        for cx, cy, ra, rb, deg in LENS:
            t = np.radians(deg); v = (U[ot, :2] - [cx, cy]) @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) / [ra, rb]; j = ot[np.hypot(*v.T) < 1.12]; ng = gz[np.hypot((U[gz, 0] - cx) / ra, (U[gz, 1] - cy) / rb) < 1.2]
            zb = U[ng, 2][cKDTree(U[ng, :2]).query(U[j, :2], 3)[1]].min(1) - .0015; print("lens", len(j), "pushed", (U[j, 2] > zb).sum()); U[j, 2] = np.minimum(U[j, 2], zb)
        hv = np.zeros(len(U), bool); hv[m.W[s.lab == L["harness"]]] = True; hv[m.W[s.lab != L["harness"]]] = False
        N = np.zeros_like(U); np.add.at(N, m.W.ravel(), np.repeat(m.fn, 3, 0)); th, r = np.arctan2(U[:, 0] - .06, U[:, 2] - .09), np.hypot(U[:, 0] - .06, U[:, 2] - .09); out = (unit(N)[:, 0] * np.sin(th) + unit(N)[:, 2] * np.cos(th)) > .15
        def basis(th, y): t, y = th, (y - .545) / .05; return np.stack([t ** a * y ** b for a in range(7) for b in range(3)], -1)
        q = hv & out; w = np.ones(q.sum()); A = basis(th[q], U[q, 1])
        for _ in range(8): k = np.linalg.lstsq(A * w[:, None], r[q] * w, rcond=None)[0]; w = 1 / (1 + ((A @ k - r[q]) / .0015) ** 2)
        fc = hv[m.W].all(1); c = U[m.W[fc]].mean(1); ct, cr = np.arctan2(c[:, 0] - .06, c[:, 2] - .09), np.hypot(c[:, 0] - .06, c[:, 2] - .09); ar = np.linalg.norm(np.cross(U[m.W[fc, 1]] - U[m.W[fc, 0]], U[m.W[fc, 2]] - U[m.W[fc, 0]]), axis=1); res = cr - basis(ct, c[:, 1]) @ k; ok = abs(res) < .010
        tg, yg = np.linspace(-1.9, 1.9, 240), np.linspace(.470, .610, 71); K = np.stack(np.meshgrid(tg, yg, indexing="ij"), -1).reshape(-1, 2); d = ((K[:, None, 0] - ct[ok]) * .085) ** 2 + (K[:, None, 1] - c[ok, 1]) ** 2; w = np.exp(-d / .006 ** 2) * ar[ok]
        off = ((w * res[ok]).sum(1) / (w.sum(1) + 2e-7)).reshape(240, 71); off = RegularGridInterpolator((tg, yg), off, bounds_error=False, fill_value=0.)     # follow the sculpted waist at large scale
        s.waist = lambda th, y: basis(th, y) @ k + off(np.stack([th, y], -1))
        c = U[m.W].mean(1); ct, cr = np.arctan2(c[:, 0] - .06, c[:, 2] - .09), np.hypot(c[:, 0] - .06, c[:, 2] - .09); k1 = (s.lab == L["coat"]) & (ct > -1.0) & (ct < -.3) & (c[:, 1] > .500) & (c[:, 1] < .595) & (abs(cr - s.waist(ct, c[:, 1])) < .013); print("steel under the coat flap", k1.sum()); s.lab[k1] = L["harness"]
        hv[m.W[s.lab == L["harness"]]] = True; hv[m.W[s.lab != L["harness"]]] = False
        q = hv & (abs(basis(th, U[:, 1]) @ k - r) < np.where(np.isin(np.arange(len(U)), m.W[k1]), .016, .010)) & (N[:, 0] * np.sin(th) + N[:, 2] * np.cos(th) > -9); a, b = m.E.T; A = s.cot(U); n = np.asarray(A.sum(1)).ravel()
        for _ in range(4): U[q] += .5 * ((A @ U)[q] / n[q, None] - U[q])                               # untangle the lumpy slots; the detail lives in the maps
        th, r = np.arctan2(U[q, 0] - .06, U[q, 2] - .09), np.hypot(U[q, 0] - .06, U[q, 2] - .09); dr = s.waist(th, U[q, 1]) - r
        print("waist fit mm", np.percentile(abs(dr), [50, 90, 100]) * 1000); U[q, 0] += np.sin(th) * dr; U[q, 2] += np.cos(th) * dr; g.set_positions(U); g.U = U.astype(np.float32)
        for cap in (.0015, .003, .003, .004, .005): g.set_positions(g.P); print("folded %d -> %d, max %.2f mm, %d vertices, area %.1f -> %.1f mm2" % g.unfold(cap=cap))
        U0, U = U, np.zeros_like(U); U[g.weld] = g.P; J = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for rnd in range(20):                                                     # vertices must stay distinct
            _, iv, ct = np.unique((U - [0, U[:, 1].min(), 0]).astype(np.float32), axis=0, return_inverse=True, return_counts=True); j = np.nonzero(ct[iv.ravel()] > 1)[0]; print("coincident vertices", len(j))
            if not len(j): break
            U[j] += .3 * ((U0[j] if rnd < 5 else J[j] @ U) - U[j])
        U[:, 1] -= U[:, 1].min(); g.P = U[g.weld].astype(np.float32); g.U = U.astype(np.float32); s.m = Mesh(g); fc = q[m.W].all(1); c = U[m.W].mean(1); print("waist faces folded", ((s.m.fn[fc, 0] * (c[fc, 0] - .06) + s.m.fn[fc, 2] * (c[fc, 2] - .09)) < 0).sum(), "of", fc.sum())

    # waist grooves traced on the sculpt: (angle, y) -> image coordinates of a 150 deg x 110 mm unroll
    GROOVE = [[(340, 5), (420, 45), (600, 68), (750, 72), (900, 60), (1060, 40), (1199, 20)], [(350, 96), (500, 131), (600, 142), (800, 139), (1000, 125), (1199, 104)], [(280, 172), (340, 190), (500, 213), (600, 226), (700, 231), (900, 223), (1199, 201)],
              [(250, 296), (300, 308), (380, 330), (500, 346), (700, 352), (900, 341), (1199, 318)], [(150, 405), (200, 425), (350, 455), (500, 474), (650, 480), (900, 470), (1199, 446)], [(150, 545), (300, 588), (500, 604), (700, 602), (900, 594), (1199, 582)]]

    def bands(s, p):
        """Waist coordinates: band index 0-4, position 0 (top) - 1 across the band, arc length."""
        th = np.arctan2(p[:, 0] - .06, p[:, 2] - .09); u = (np.degrees(th) + 75) / 150 * 1199; v = (.595 - p[:, 1]) / .11 * 699; R = np.array([np.interp(u, *np.array(q, float).T) for q in s.GROOVE])
        i = np.clip((v[None] > R).sum(0) - 1, 0, 4); j = np.arange(len(p)); return i, (v - R[i, j]) / (R[i + 1, j] - R[i, j]), th * .085, u

    # ---- texel helpers -----------------------------------------------------------------------------------------
    def raster(s):
        g = s.g; m = g.raster(RES); s.mask = m["mask"]; s.p, s.n = m["pos"][s.mask].astype(np.float32), m["nrm"][s.mask]; s.f = m["fid"][s.mask]; t = m["tan"][s.mask]
        s.t = unit(t - s.n * (t * s.n).sum(1, keepdims=True)); w = g.T[g.F[s.f, 0], 3:]; s.b = np.cross(s.n, s.t) * w; s.L = s.lab[s.f]; s.yx = np.nonzero(s.mask)

    def grid(s, v): o = np.zeros(s.mask.shape + v.shape[1:], np.float32); o[s.mask] = v; return o

    def full(s, v): return s.g.dilate(s.grid(v), s.mask)

    def edge(s, sel, reach=.03):
        """Signed distance (metres, + inside) of every texel to the crease outline of a face set."""
        m = s.m; q = m.fe[sel[m.a] != sel[m.b]]; A, B = m.U[q[:, 0]], m.U[q[:, 1]]; n = np.maximum(np.ceil(np.linalg.norm(B - A, axis=1) / .0003).astype(int), 1) + 1
        i = np.repeat(np.arange(len(q)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); t = (k / (n[i] - 1))[:, None]
        d = np.minimum(cKDTree(A[i] * (1 - t) + B[i] * t).query(s.p, distance_upper_bound=reach)[0], reach); return np.where(sel[s.f], d, -d)

    def relief(s):
        """Baked detail normals, de-noised without losing seams, plus object-space concavity / convexity."""
        H = len(s.nm0); k = RES // H; m2 = s.mask.reshape(H, k, H, k).any((1, 3)); x = s.nm0 / 127.5 - 1.; soft = np.isin(s.lab, [L[q] for q in ("coat", "lining", "trouser", "turtle")]); 
        def blur(a, sg): w = gaussian_filter(m2 * 1., sg) + 1e-6; return np.stack([gaussian_filter(a[..., c] * m2, sg) / w for c in range(3)], -1)
        lo = blur(x, 4); d = np.linalg.norm(blur(x, 1.0) - lo, axis=2); w = ss(.07, .20, gaussian_filter(d, 1.0))[..., None]; cloth = unit(lo * (1 - w) + blur(x, .7) * w); fine = unit(blur(x, .8))
        up = lambda a: np.stack([map_coordinates(a[..., c], [(s.yx[0] + .5) / k - .5, (s.yx[1] + .5) / k - .5], order=1, mode="nearest") for c in range(3)], -1)
        q = soft[s.f][:, None]; s.nt = unit(np.where(q, up(s.g.dilate(cloth, m2)), up(s.g.dilate(fine, m2)))); s.N = unit(s.t * s.nt[:, :1] + s.b * s.nt[:, 1:2] + s.n * s.nt[:, 2:])
        s.waist_normals(); s.regrade("skin", .0032); s.regrade("tent", .0013); s.regrade("glasses", .0015); s.regrade("coat", .0022); s.regrade("trouser", .0022)
        i = np.arange(0, len(s.p), max(1, round(3 * (RES / 4096) ** 2))); p, N = s.p[i], s.N[i]; T = cKDTree(p); C = []
        for q in np.array_split(np.arange(len(i)), 40):
            d, j = T.query(p[q], 24, distance_upper_bound=.006); ok = np.isfinite(d); j[~ok] = 0; d = np.where(ok, d, 1).astype(np.float32); e = p[j] - p[q][:, None]; c = ((N[j] - N[q][:, None]) * e).sum(2) / (d * d + 1e-7)
            w = np.exp(-(d / .0028) ** 2) * (d > 1e-5) * ((N[j] * N[q][:, None]).sum(2) > -.3); C.append(((c * w).sum(1) / (w.sum(1) + 1e-6)).astype(np.float32))
        C = np.concatenate(C); s.curv = np.concatenate([C[T.query(q, 4)[1]].mean(1) for q in np.array_split(s.p, 40)]) / 1000      # 1/mm, + convex

    def waist_normals(s):
        """Waist bands shade from the fitted smooth surface, not from the coarse facets."""
        i = np.nonzero(s.L == L["harness"])[0]; p = s.p[i]; th = np.arctan2(p[:, 0] - .06, p[:, 2] - .09); e = .02; r = s.waist(th, p[:, 1]); q = lambda t: s.waist(t, p[:, 1])[:, None] * np.stack([np.sin(t), 0 * t, np.cos(t)], 1); v = q(th + e) - q(th - e); ry = (s.waist(th, p[:, 1] + .001) - s.waist(th, p[:, 1] - .001)) / .002
        o = unit(np.stack([-v[:, 2], np.zeros(len(i)), v[:, 0]], 1)); o *= np.sign(o[:, 0] * np.sin(th) + o[:, 2] * np.cos(th))[:, None]; o[:, 1] = -ry; o = unit(o); f = (s.n[i] * o).sum(1); o = np.where((f > -.2)[:, None] & (abs(np.hypot(p[:, 0] - .06, p[:, 2] - .09) - r) < .008)[:, None], o, s.n[i]); s.N[i] = o; s.nt[i] = np.stack([(o * s.t[i]).sum(1), (o * s.b[i]).sum(1), (o * s.n[i]).sum(1).clip(.12)], 1)

    def regrade(s, part, r, src=None):
        """Edge-aware object-space smoothing of a part's normals across UV seams and mesh facets."""
        i = np.nonzero(s.L == L[part])[0]; V = (s.N if src is None else src)[i]; p, n = s.p[i], s.n[i]; vx = max(r / 2.2, .0007)
        key = np.unique(np.c_[np.floor(p / vx), np.round(n * 1.2)].astype(np.int32), axis=0, return_inverse=True)[1].ravel(); m = np.bincount(key); av = lambda a: np.stack([np.bincount(key, a[:, c]) for c in range(3)], 1) / m[:, None]
        P, Q = av(p), unit(av(V)); T = cKDTree(P); o = np.empty_like(V)
        for q in np.array_split(np.arange(len(i)), max(1, len(i) // 150000)):
            d, j = T.query(p[q], 28); w = np.exp(-(d / r) ** 2) * m[j] * np.clip((Q[j] * V[q][:, None]).sum(2), .001, 1) ** 4; o[q] = (Q[j] * w[..., None]).sum(1)
        o = unit(o); s.N[i] = o; s.nt[i] = np.stack([(o * s.t[i]).sum(1), (o * s.b[i]).sum(1), (o * s.n[i]).sum(1).clip(.05)], 1)

    def smooth3(s, v, sel, r, k=24):
        """Gaussian smoothing over 3D neighbours (crosses UV seams)."""
        i = np.nonzero(sel)[0]; T = cKDTree(s.p[i]); d, j = T.query(s.p[i], k); w = np.exp(-(d / r) ** 2); o = v[i][j]; return (o * w.reshape(w.shape + (1,) * (o.ndim - 2))).sum(1) / w.sum(1).reshape((-1,) + (1,) * (o.ndim - 2))

    def nz(s, w, f, seed=0, oct=3, k=1):
        """Noise evaluated only on a part's texels."""
        i = np.nonzero(w > 0)[0]; o = np.full(len(s.p), .5, np.float32); o[i] = s.noise(s.p[i] * k, f, seed, oct); return o

    @staticmethod
    def noise(p, f, seed=0, oct=3):
        """Cheap tileable value noise, 0-1."""
        o, A = 0, 0; p = np.asarray(p, np.float32); rng = np.random.default_rng(seed); 
        for k in range(oct):
            G = rng.random((24, 24, 24)).astype(np.float32); o = o + map_coordinates(G, (p * f * 2 ** k + 5.3 * k).T % 24, order=1, mode="grid-wrap") * .5 ** k; A += .5 ** k
        return o / A

    # ---- paint -------------------------------------------------------------------------------------------------
    def paint(s):
        N = len(s.p); s.al = np.tile(rgb("26291F"), (N, 1)).astype(np.float32); s.ro = np.full(N, .8, np.float32); s.me = np.zeros(N, np.float32); s.h = np.zeros(N, np.float32); s.em = np.zeros((N, 3), np.float32); s.flat = np.zeros(N); s.aa = {}
        cav, cvx = ss(.02, .25, -s.curv), ss(.03, .25, s.curv); s.cav, s.cvx = cav, cvx
        m = s.m; e = m.fe[((s.lab[m.a] == L["vest"]) & (s.lab[m.b] == L["turtle"])) | ((s.lab[m.b] == L["vest"]) & (s.lab[m.a] == L["turtle"]))]; q = m.U[e].mean(1); q = q[(q[:, 0] > .062) & (q[:, 1] < .70)]
        ys = np.arange(.560, .7205, .001); g = np.exp(-((ys[:, None] - q[:, 1]) / .013) ** 2) + 1e-9; s.far = np.c_[(g @ q[:, 0]) / g.sum(1), ys, (g @ q[:, 2]) / g.sum(1)]; print("far jacket edge", len(q), s.far[::40].round(3).tolist())
        for k in ("turtle", "vest"):
            w, sd = s.part(k); x, y, z = s.p.T; i = np.isin(s.L, [L["vest"], L["turtle"]]) & (x > .062) & (y > .56) & (y < .712) & (cKDTree(s.far).query(s.p, distance_upper_bound=.013)[0] < 1); v = ss(-.0005, .0005, x[i] - np.interp(y[i], ys, s.far[:, 0])); w = w.copy(); w[i] = v if k == "vest" else 1 - v; s.aa[k] = (w, sd)
        for k in ("coat", "lining", "trouser", "turtle", "vest", "harness", "glove", "boot", "skin", "hair", "glasses", "tent"): getattr(s, k)()
        s.buttons(); s.put()

    def mix(s, w, c, ro=None, me=None):
        i = np.nonzero(np.asarray(w) > 0)[0]; w = np.asarray(w, np.float32)[i]; pick = lambda v, d: np.asarray(v, np.float32)[i] if np.ndim(v) > d else np.float32(v)
        s.al[i] += (pick(c, 1) - s.al[i]) * w[:, None]
        if ro is not None: s.ro[i] += (pick(ro, 0) - s.ro[i]) * w
        if me is not None: s.me[i] += (me - s.me[i]) * w

    def part(s, k, aa=.0004): 
        if k not in s.aa: s.sd = s.edge(s.lab == L[k]); s.aa[k] = (ss(-aa, aa, s.sd).astype(np.float32), s.sd.astype(np.float32))
        return s.aa[k]

    def tri(s, fn, sharp=4):
        """Triplanar evaluation of fn(u, v)."""
        w = abs(s.n) ** sharp; w /= w.sum(1, keepdims=True); p = s.p; return fn(p[:, 2], p[:, 1]) * w[:, 0] + fn(p[:, 0], p[:, 2]) * w[:, 1] + fn(p[:, 0], p[:, 1]) * w[:, 2]

    def cloth(s, k, dark, base, light, pitch, amp, ro, depth, hem=()):
        w, sd = s.part(k); tw = s.tri(lambda u, v: .5 + .5 * np.sin(2 * np.pi * (v + .35 * u) / pitch)); br = s.nz(w, 55, 1); fz = s.nz(w, 420, 2, 2, np.array([1, .5, 1]))
        t = np.clip(.45 + (br - .5) * .55 + (fz - .5) * .35 + (tw - .5) * amp, 0, 1); c = dark + (light - dark) * t[:, None]; c += (base - c) * .5
        s.mix(w, c, ro, 0); s.mix(w * s.cav * .55, dark * .55); s.mix(w * s.cvx * .30, light * 1.12); s.h += w * tw * depth
        for d in hem:                                                        # stitched seam line parallel to the edge
            g = ss(.0009, .0003, abs(sd - d)) * w; s.mix(g * .6, dark * .5); s.h -= g * .00022
        return w, sd

    def coat(s): s.cloth("coat", rgb("171814"), rgb("26271F"), rgb("383A30"),   .0030, .20, .84, .00007, (.006,))

    def lining(s): s.cloth("lining", rgb("100D0C"), rgb("1A1513"), rgb("251E1A"), .0026, .15, .62, .00003)

    def trouser(s): s.cloth("trouser", rgb("171412"), rgb("25211E"), rgb("342F2A"), .0026, .16, .86, .00005)

    def turtle(s):
        w, sd = s.part("turtle"); w = np.where(np.isin(s.L, [L["skin"], L["turtle"]]), np.where(s.p[:, 1] > .73, 1 - s.collar(), w), w); th = np.arctan2(s.p[:, 0] - .066, s.p[:, 2] - .09); rib = .5 + .5 * np.cos(th * 2 * np.pi / .046); y = s.p[:, 1]; rib = rib ** .7; n = s.nz(w, 300, 5, 2)
        s.mix(w, rgb("0D0E11") + (rgb("23252B") - rgb("0D0E11")) * np.clip(rib * .75 + (n - .5) * .4, 0, 1)[:, None], .9, 0); s.mix(w * s.cav * .5, rgb("060607")); s.h += w * rib * .00030

    def soft(s, A, B, r, box):
        """Smoothed border between two parts, for places where the outline runs over open facets (1 = part A)."""
        i = np.nonzero(np.isin(s.L, [L[A], L[B]]) & box)[0]; o = (s.L == L[A]).astype(np.float32); P, k = np.unique(np.floor(s.p[i] / .0008), axis=0, return_inverse=True); k = k.ravel(); m = np.bincount(k)
        v = np.bincount(k, s.L[i] == L[A]) / m; P = (P + .5) * .0008; T = cKDTree(P); d, j = T.query(P, 60); g = np.exp(-(d / r) ** 2); v = (v[j] * g).sum(1) / g.sum(1)
        for q in np.array_split(i, 8): d, j = T.query(s.p[q], 8); g = np.exp(-(d / .0009) ** 2) + 1e-9; o[q] = ss(.40, .60, (v[j] * g).sum(1) / g.sum(1))
        return o

    def collar(s):
        """Neck line between skin and turtleneck (1 = skin); the left side of the neck has no crease, so it is traced."""
        if "neck" not in s.aa:
            x, y, z = s.p.T; o = s.soft("skin", "turtle", .0022, (y < .80) & (y > .735)); i = np.nonzero(np.isin(s.L, [L["skin"], L["turtle"]]) & (x > .078) & (y < .80) & (y > .73))[0]; u, v = s.m.project("neckL", s.p[i])
            yl = np.interp(u, [340, 478, 523, 581, 627, 667, 690, 702], [645, 642, 612, 568, 522, 455, 372, 250]); k = u > 340; o[i[k]] = ss(4, -4, v - yl)[k] * (u[k] < 760); s.aa["neck"] = o
        return s.aa["neck"]

    def leather(s, k, dark, base, light, ro):
        w, sd = s.part(k); n = s.nz(w, 60, 7); g = s.nz(w, 380, 8, 2); c = base + (light - dark) * ((n - .5) * .6 + (g - .5) * .28)[:, None]; s.mix(w, c.clip(0), ro, 0)
        s.mix(w * s.cav * .7, dark * .6, ro + .12); s.mix(w * s.cvx * .45, light, ro - .08); s.h += w * g * .00016; return w, sd

    def vest(s):
        w, sd = s.leather("vest", rgb("251A13"), rgb("453327"), rgb("6A5240"), .52); q = s.p; ok = np.isin(s.L, [L["vest"], L["turtle"]])
        for view, px, lo, hi in (("front", [(478, 296), (468, 380), (452, 450), (436, 520), (422, 580), (409, 640)], .50, .705), ("far", None, .56, .708)):   # traced jacket front edges
            e = resamp(s.m.cast(view, px)[1] if px else s.far, .0004); e = gaussian_filter1d(e, 25, axis=0, mode="nearest"); left = view == "front"; t, j = cKDTree(e).query(q, distance_upper_bound=.012); j = np.minimum(j, len(e) - 1); z = (ok if not left else (s.L == L["vest"]) & (s.n[:, 2] > .1)) * (q[:, 1] < hi) * (q[:, 1] > lo)
            c = .0018 if left else 0.; z = z * (left | (q[:, 0] > .062)); s.mix(ss(.0030, .0025, abs(t - c)) * z, rgb("15100D"), .8, 0); a = j * .0004; tooth = ss(.2, .5, np.sin(2 * np.pi * a / .0030) * .5 + .5) * ss(.0014, .0009, abs(t - c)) * z; s.mix(tooth, rgb("94804F"), .36, 1); s.h += tooth * .0004
            st = ss(.0008, .0003, abs(t - .0072)) * z * (s.L == L["vest"]); s.mix(st * .6, rgb("20130D")); s.h -= st * .00015

    def glove(s):
        w, sd = s.leather("glove", rgb("20130D"), rgb("3D2519"), rgb("5E3E2C"), .46); g = ss(.0009, .0003, abs(sd - .005)) * w; s.mix(g * .6, rgb("150C08")); s.h -= g * .0002

    def boot(s):
        w, sd = s.leather("boot", rgb("1E110B"), rgb("3E2415"), rgb("664027"), .36); y = s.p[:, 1].copy()
        k = (s.L == L["boot"]) & (s.p[:, 0] > 0); q = s.m.U[np.unique(s.m.W[s.lab == L["boot"]])]; q = q[(q[:, 0] > 0) & (q[:, 1] < .03)]; r = linprog([-1, -q[:, 0].mean(), -q[:, 2].mean()], A_ub=np.c_[np.ones(len(q)), q[:, 0], q[:, 2]], b_ub=q[:, 1], bounds=[(None, None)] * 3).x; print("sole plane", r.round(4)); y[k] -= r[0] + s.p[k][:, [0, 2]] @ r[1:]       # the raised foot has a tilted sole
        so = w * ss(.0125, .0115, y); s.mix(so, rgb("15100D"), .78, 0); wl = w * ss(.0010, .0004, abs(y - .0140)); s.mix(wl * .8, rgb("7A5A3C"), .6); s.h -= so * .0003

    def shade(s, i, o):
        """Store object-space normals for texels i."""
        o = unit(o); s.N[i] = o; s.nt[i] = np.stack([(o * s.t[i]).sum(1), (o * s.b[i]).sum(1), (o * s.n[i]).sum(1).clip(.15)], 1)

    def band_height(s, p):
        """Waist relief (metres) as a function of position, so its normals do not depend on the UV layout."""
        i, v, a, u = s.bands(p); top = i == 0; lip = lambda c, r: ss(r, r * .45, abs(v - c)); h = -.0016 * (ss(.055, .02, v) + ss(.945, .98, v)) + .0007 * (lip(.17, .075) + lip(.90, .07)) * ~top - .0005 * ss(.24, .29, v) * ss(.84, .79, v) * ~top
        for lo, hi, off in s.SLOTS:
            q, f = s.slots(i, u, lo, hi); h = h - .0011 * q * ss(.12, .20, f) * ss(.88, .80, f) * ss(.36, .41, v) * ss(.72, .67, v) + .0004 * q * ss(.29, .32, v) * ss(.79, .76, v)
        return h

    SLOTS = ((482, 762, 0), (880, 1005, 0), (330, 412, 0))

    def slots(s, i, u, lo, hi):
        lo2 = lo - 10 * np.clip(i - 1, 0, 3) * (lo < 880); return ss(lo2, lo2 + 5, u) * ss(hi, hi - 5, u) * (i > 0), (u - lo2) / (hi - lo2) * round((hi - lo) / 1199 * 2.618 * 85 / 6.4) % 1

    def harness(s):
        w, sd = s.part("harness"); i, v, a, u = s.bands(s.p); a = a * 1000; H = 17.; lip = lambda c, r: ss(r, r * .45, abs(v - c)); 
        gap = ss(.055, .02, v) + ss(.945, .98, v); br = s.noise(np.c_[a * .02, v * 90, i * 3.1], 1., 11, 2); c = rgb("6E7175") + (br[:, None] - .5) * 22; top = i == 0
        c = np.where(top[:, None], rgb("A9ACB0") + (br[:, None] - .5) * 16, c); s.mix(w, c, .30, 1)
        rail = (lip(.17, .075) + lip(.90, .07)) * ~top; s.mix(w * rail, rgb("B9BCC0"), .22, 1)
        ch = ss(.24, .29, v) * ss(.84, .79, v) * ~top; s.mix(w * ch * .55, rgb("3E4145"), .36, 1)
        slot = np.zeros(len(v))
        for lo, hi, off in s.SLOTS:
            q, f = s.slots(i, u, lo, hi)
            slot = np.maximum(slot, q * ss(.12, .20, f) * ss(.88, .80, f) * ss(.36, .41, v) * ss(.72, .67, v)); fr = q * ss(.29, .32, v) * ss(.79, .76, v); s.mix(w * fr * .8, rgb("84878B"), .3, 1)
        s.mix(w * slot, rgb("0B0C0E"), .6, .6); s.mix(w * gap, rgb("08090A"), .7, .6)
        k = np.nonzero(s.L == L["harness"])[0]; n = s.N[k]; e1 = unit(np.stack([n[:, 2], 0 * n[:, 0], -n[:, 0]], 1)); e2 = np.cross(n, e1); d = .0003; g = lambda e: ((s.band_height(s.p[k] + d * e) - s.band_height(s.p[k] - d * e)) / (2 * d))[:, None] * e
        s.shade(k, n - (g(e1) + g(e2)).clip(-1.5, 1.5) * w[k, None])

    def glasses(s):
        w, sd = s.part("glasses", .0003); s.mix(w, rgb("A08350"), .28, 1); x, y, z = s.p.T
        for cx, cy, a, b, deg in LENS:        # round lenses; everything else is gold wire
            t = np.radians(deg); u, v = x - cx, y - cy; u, v = np.cos(t) * u + np.sin(t) * v, np.cos(t) * v - np.sin(t) * u; q = np.hypot(u / a, v / b); d = (q - 1) * (a * b) / np.maximum(np.hypot(b * u / a, a * v / b) / np.maximum(q, 1e-6), 1e-6)
            le = w * ss(-.0006, -.0018, d) * (z > .205); s.mix(le, rgb("07090E"), .10, 0)
            k = np.nonzero((le > 0) & (s.n[:, 2] > .2))[0]; n0 = unit(s.n[k].mean(0)); e1 = unit(np.cross([0, 1, 0], n0)); e2 = np.cross(n0, e1); f = le[k, None]; s.shade(k, s.N[k] * (1 - f) + f * (n0 + .22 * (u[k, None] / a * e1 + v[k, None] / b * e2)))

    def flow(s, sel, r=.004):
        """Smoothed direction of least normal change (along the hair clumps)."""
        i = np.nonzero(sel)[0]; p, n = s.p[i], s.N[i]; T = cKDTree(p); d, j = T.query(p, 40); j = j[:, 1::2]; e = p[j] - p[:, None]; dn = n[j] - n[:, None]; w = np.exp(-(d[:, 1::2] / .003) ** 2)
        J = np.einsum("nk,nka,nkb->nab", w, e, dn) / np.maximum(np.einsum("nk,nka,nka->n", w, e, e), 1e-12)[:, None, None]; Q = J @ J.transpose(0, 2, 1); Q /= np.trace(Q, axis1=1, axis2=2)[:, None, None] + 1e-6
        for _ in range(3): Q = self_smooth(p, Q, r)
        nn = s.n[i][:, :, None]; P = np.eye(3) - nn @ nn.transpose(0, 2, 1); t = np.linalg.eigh(P @ Q @ P + 9 * nn @ nn.transpose(0, 2, 1))[1][:, :, 0]; return i, unit(t)

    def lic(s, i, t, step=.0009, n=14, seed=3, size=.0012):
        """Line-integral noise along t: streaks that follow the sculpt."""
        p = s.p[i]; T = cKDTree(p); rng = np.random.default_rng(seed); q = np.floor(p / size).astype(int); _, k = np.unique(q, axis=0, return_inverse=True); w0 = rng.random(k.max() + 1)[k.ravel()]; o = w0.copy(); c = 1.
        for sg in (1, -1):
            x = p.copy(); d = t * sg
            for a in range(n):
                x = x + d * step; j = T.query(x)[1]; tn = t[j]; d = tn * np.sign((tn * d).sum(1))[:, None]; wt = 1 - a / n; o += w0[j] * wt; c += wt
        o /= c; return np.clip((o - o.mean()) / (o.std() * 3.6) + .5, 0, 1)

    def hair(s):
        w, sd = s.part("hair"); sel = sd > -.012; i, t = s.flow(sel); st = s.lic(i, t); s2 = s.lic(i, t, seed=9, size=.0026); f = np.zeros(len(w)); f[i] = st; g = np.zeros(len(w)); g[i] = s2
        w = s.soft("hair", "skin", .0012, s.p[:, 1] > .76) * np.isin(s.L, [L["hair"], L["skin"]]); s.aa["hair"] = (w, sd)
        c = rgb("1D130D") + (rgb("5E4634") - rgb("1D130D")) * np.clip(.40 + (f - .5) * .95 + (g - .5) * .55, 0, 1)[:, None]; s.mix(w, c, .50, 0); s.mix(w * s.cav * .75, rgb("0C0705"), .7); s.mix(w * s.cvx * .35, rgb("725840"), .44); s.h += w * (f * .00035 + g * .0004)
        s.hs = f

    def skin(s):
        w, sd = s.part("skin", .0005); hd = s.part("hair")[1]; w = np.maximum((s.L == L["skin"]) * 1., (s.L == L["hair"]) & (hd < .004)); w = np.where(np.isin(s.L, [L["skin"]]), w * s.collar(), w); w = np.maximum(w, (s.L == L["turtle"]) * s.collar()); x, y, z = s.p.T; n = s.nz(w, 90, 21); po = s.nz(w, 700, 22, 2); s.mix(w, rgb("C28E6C") + (n[:, None] - .5) * [16, 12, 10] + (po[:, None] - .5) * 7, .55, 0)
        blob = lambda c, r: np.exp(-(((s.p - c) / r) ** 2).sum(1)); H = lambda *q: s.m.cast("face", q)[1]
        nose, cl, cr, chin, up = H((490, 700), (270, 700), (680, 700), (470, 960 - 80), (490, 780)); s.mix(w * (blob(nose, .010) * .30 + (blob(cl, .016) + blob(cr, .016)) * .22), rgb("B06A4F"))
        beard = np.clip(ss(.775, .760, y) + blob(up, .008) * .8 + ss(.17, .185, z) * 0, 0, 1) * (y > .72) * ss(.13, .17, z); s.mix(w * beard * (.20 + .16 * po), rgb("6A574C"))
        s.mix(w * s.cav * .55 * np.where((y > .785) & (z > .17), .0, 1), rgb("8A5640")); s.mix(w * s.cvx * .22, rgb("D6A684"), .48)
        # lips, traced on the sculpt
        up_ = H((325, 830), (400, 806), (450, 808), (490, 815), (530, 808), (580, 806), (650, 828)); mid = H((325, 832), (400, 826), (490, 828), (580, 828), (650, 830)); lo = H((325, 834), (400, 866), (490, 874), (580, 868), (650, 832))
        f = lambda P, X: np.interp(X, P[:, 0], P[:, 1]); X = x; ins = (X > mid[0, 0]) & (X < mid[-1, 0]) & (z > .19); yu, ym, yl = f(up_, X), f(mid, X), f(lo, X)
        lp = ins * ss(-.0006, .0006, yu + .0004 - y) * ss(-.0006, .0006, y - yl + .0003); s.mix(w * lp * .75, rgb("9A5A4A"), .42); s.mix(w * lp * ss(ym, ym - .001, y) * .35, rgb("B87362")); s.mix(w * ins * ss(.0010, .0003, abs(y - ym)) * .85, rgb("3A1A14"))
        # brows: tapered hair strokes on the brow ridge
        for q, sg in ((((456, 372), (410, 350), (330, 334), (260, 334), (205, 352)), -1), (((524, 372), (570, 354), (650, 342), (720, 340), (775, 360)), 1)):
            P = H(*q); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]; T = np.linspace(0, l[-1], 60); Q = np.stack([np.interp(T, l, P[:, k]) for k in range(2)], 1); Q = gaussian_filter1d(Q, 4, axis=0, mode="nearest")
            d, i = cKDTree(Q).query(s.p[:, :2]); k = T[i] / l[-1]; tg = unit(np.gradient(Q, axis=0))[i]; of = ((s.p[:, :2] - Q[i]) * np.c_[-tg[:, 1], tg[:, 0]]).sum(1) * sg; along = T[i]
            wd = np.interp(k, [0, .12, .6, .85, 1], [.0012, .0021, .0022, .0015, .0002]); q1 = (along * .9 + of * .8 * np.interp(k, [0, .4, 1], [-1.6, .6, .5])) / .0009 + 50; stk = np.interp(q1, np.arange(400), np.random.default_rng(12).random(400))
            b = ss(.0003, .0011, wd) * ss(wd + .0004, wd - .0004, abs(of) + (stk - .5) * .0002) * ss(.0002, .0014, along) * (z > c_min(P)) * (np.linalg.norm(s.p[:, :2] - Q[i], axis=1) < .006); s.mix(w * b * (.84 + .14 * stk), rgb("24170F"), .7); s.h += w * b * stk * .0002

    def tent(s):
        w, sd = s.part("tent"); claw = np.zeros(len(w)); n = s.nz(w, 45, 31)
        c = rgb("54575C") + (n[:, None] - .5) * 12; s.mix(w, c, .30, 1); cl = np.zeros(len(w))
        for k, c0 in CORES.items(): cl = np.maximum(cl, ss(.150, .140, np.linalg.norm(s.p - np.array(c0), axis=1)) * ss(.031, .035, cKDTree(s.axis[k][:-12]).query(s.p, distance_upper_bound=.05)[0]))
        cl = cl * w; s.mix(cl, rgb("45484D") + (n[:, None] - .5) * 10, .34); s.mix(w * ss(.02, .17, s.curv) * (.9 - .1 * cl), rgb("BDC0C5"), .22); s.mix((w - cl) * ss(.008, .11, -s.curv) * .96, rgb("07080A"), .62); s.mix(cl * ss(.05, .20, -s.curv) * .85, rgb("121316"), .5)
        for k, (cx, cy, rl, rp) in HUB.items():
            an = np.arange(0, 6.2, .3); f, H = s.m.cast(k, np.r_[[(cx, cy)], np.c_[cx + rp * np.cos(an), cy + rp * np.sin(an)]]); c = H[0]; Q = H[1:]; Q = Q[abs(Q[:, 2] - np.median(Q[:, 2])) < .008]
            _, sv, vt = np.linalg.svd(Q - Q.mean(0)); n = vt[2] * np.sign(vt[2, 2]); d = s.p - c; h = d @ n; r = np.linalg.norm(d - h[:, None] * n, axis=1) * 1000; q = w * (abs(h) < .012) * (r < 24) * (s.n @ n > -.2); print(k, c.round(4), n.round(2))
            s.mix(q * ss(rl + 1.2, rl + 1.8, r) * ss(rl + 5.4, rl + 4.8, r), rgb("8E9196"), .24, 1); s.mix(q * ss(rl + 1.8, rl + 1.2, r), rgb("050506"), .5, .5); le = q * ss(rl + .3, rl - .3, r); x = r / rl
            hot = ss(.62, .05, x)[:, None]; e = rgb("DE2606") * (1 - hot) + rgb("FFB040") * hot; e = e * (1 - .8 * ss(.12, .05, abs(x - .60)))[:, None] * (1 - .5 * ss(.75, 1.0, x))[:, None]; s.mix(le, e * .8, .25, 0); s.em += (e - s.em) * le[:, None]; s.flat = np.maximum(s.flat, le)

    def buttons(s):
        for v, px in BUTTONS.items():
            F, P = s.m.cast(v, px)
            for f, c in zip(F, P):
                n = s.m.fn[f]; q = (np.linalg.norm(s.p - c, axis=1) < .012) & (s.L == L["coat"]); n = unit(s.n[q].mean(0)); d = s.p - c; r = np.linalg.norm(d - (d @ n)[:, None] * n, axis=1); r = np.where(q, r, 1)
                w = ss(.0074, .0068, r); s.mix(w, rgb("15130F"), .36, 0); s.mix(w * ss(.0012, .0005, abs(r - .0058)) * .8, rgb("3A352E"), .3); e1 = unit(np.cross(n, [0, 1, .01])); e2 = np.cross(n, e1); s.mix(ss(.0095, .0074, r) * (1 - w) * .5, rgb("0C0D0A"))
                for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)): s.mix(q * ss(.0011, .0006, np.hypot(d @ e1 - a * .0017, d @ e2 - b * .0017)), rgb("050404"), .8)

    def put(s):
        g = s.g; g.set_image("albedo", s.full(s.al.clip(0, 255)).round()); half = lambda a: a.reshape(RES // 2, 2, RES // 2, 2, -1).mean((1, 3)).clip(0, 255).round()
        ao = s.orm0[s.yx[0] * len(s.orm0) // RES, s.yx[1] * len(s.orm0) // RES, 0] / 255.; ao = np.where(s.L == L["harness"], np.maximum(ao, .85), ao); g.set_image("orm", half(s.full(np.stack([(.35 + .65 * ao) * 255, s.ro.clip(.04, 1) * 255, s.me * 255], 1)))); g.set_image("emissive", half(s.full(s.em)))
        tx = np.linalg.norm(s.p[1:] - s.p[:-1], axis=1); tx = np.median(tx[np.diff(s.yx[1]) == 1]); H = gaussian_filter(s.full(s.h), .8) / tx; gy, gx = np.gradient(H); gx, gy = gx[s.mask], gy[s.mask]; nt = s.nt * (1 - s.flat[:, None]) + [0, 0, 1] * s.flat[:, None]; nt = unit(nt)
        nt = unit(np.stack([nt[:, 0] / nt[:, 2].clip(.15) - gx, nt[:, 1] / nt[:, 2].clip(.15) + gy, np.ones(len(gx))], 1)); g.set_image("normal", ((s.full(nt) * .5 + .5) * 255).round().clip(0, 255)); print("texel mm", tx * 1000)


def c_min(P): return P[:, 2].min() - .012


def self_smooth(p, Q, r):
    T = cKDTree(p); d, j = T.query(p, 24); w = np.exp(-(d / r) ** 2); o = 0
    for k in range(24): o = o + Q[j[:, k]] * w[:, k][:, None, None]
    return o / w.sum(1)[:, None, None]


def main():
    out = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "models/doc_ock.glb"); src = sys.argv[1] if len(sys.argv) > 1 else None
    if not src:
        t = tempfile.NamedTemporaryFile(suffix=".glb", delete=False); t.write(subprocess.check_output(["git", "-C", str(ROOT), "show", BASE])); t.close(); src = t.name
    d = DocOck(src); d.segment(); d.geometry(); d.raster(); d.relief(); d.paint(); d.g.save(out)


if __name__ == "__main__": main()
