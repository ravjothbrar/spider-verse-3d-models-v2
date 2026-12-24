#!/usr/bin/env python3
"""Natural pose for Spider-Man India (run after refine.py): pose.py in.glb out.glb
Right arm raised with a bent elbow, left arm loosely bent, slight chest twist, head turn and a step. Topology, UVs and textures are untouched.
Each joint rotates vertices by weight * angle about its pivot (distal joints first, all in rest coordinates), so limbs keep their length and volume."""
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); from glbio import GLB, unit
A3 = lambda *v: np.array(v, float)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

# target directions of upper arm and forearm (y up, +z front); curl = finger joints in degrees; wrist = extra rotation vector. side -1 = his right (-X)
POSE = {-1: dict(upper=A3(-.55, -.80, .15), fore=A3(-.62, .68, .40), wrist=A3(0, 0, 0), curl=(78, 92)),
        1: dict(upper=A3(.42, -.85, .30), fore=A3(.45, -.50, .74), wrist=A3(0, 0, 0), curl=(78, 92))}
CHEST, HEAD, STEP = A3(2, 10, -2.5), A3(3, -16, 4), .060

def align(a, b):
    a, b = unit(a[None])[0], unit(b[None])[0]; v = np.cross(a, b); l = np.linalg.norm(v); return Rot.from_rotvec(v / max(l, 1e-9) * np.arctan2(l, a @ b))

def vnormals(P, F):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.zeros_like(P)
    for k in range(3): np.add.at(N, F[:, k], n)
    return unit(N)

def prop(g, hand):
    """White web line stretched between the fists with the gold spool-shaped bangle slung on it."""
    import manifold3d as mf; from fuse import fuse; M = mf.Manifold; a, b = hand[-1], hand[1]; c = a + (b - a) * .62 + A3(0, -.045, .012); axis = unit(A3(.34, .88, .34)[None])[0]
    x = unit(np.cross(axis, A3(0, 0, 1))[None])[0]; k = 1.25; R = np.c_[x, np.cross(axis, x), axis, c / k] * k; lathe = lambda pts: mf.CrossSection([np.array(pts, float)]).revolve(32).transform(R)
    half = [(0, .008), (.0165, .008), (.0165, .0125), (.0225, .0135), (.0250, .0165), (.0240, .0195), (.0262, .0290), (.0300, .0335), (.0330, .0350), (.0335, .0380), (.0315, .0395), (.0285, .0385), (.0235, .0320), (.0195, .0240), (0, .0225)]
    cup = lambda s: lathe([(r, z * s) for r, z in (half if s > 0 else half[::-1])]); core = lathe([(0, -.0135), (.0150, -.0135), (.0146, -.006), (.0146, .006), (.0150, .0135), (0, .0135)])
    ball = M.sphere(1, 12); rod = lambda p, q, r: M.batch_hull([ball.scale((r, r, r)).translate(tuple(p)), ball.scale((r, r, r)).translate(tuple(q))]); at = lambda r, t, z: R[:, 0] * r * np.cos(t) + R[:, 1] * r * np.sin(t) + axis * z * k + c
    ribs = M.batch_boolean([rod(at(.0148, t, -.0105), at(.0148, t, .0105), .0011) for t in np.arange(12) * np.pi / 6], mf.OpType.Add); r = .0033
    line = [rod(a, c, r), rod(c, b, r)]
    wrap = lathe([(0, -.0062)] + [(.0163 + .0020 * abs(np.sin((z + .0060) / .0040 * np.pi)), z) for z in np.linspace(-.0060, .0060, 19)] + [(0, .0062)]); line.append(wrap)      # three turns of web round the waist; print("bangle at", c.round(3))
    fuse(g, dict(gold=(cup(1) + cup(-1), (226, 160, 42), .9, .32), red=(core, (196, 40, 44), 0, .6), purple=(ribs, (88, 28, 92), 0, .6), web=(M.batch_boolean(line, mf.OpType.Add), (244, 244, 248), 0, .5)))

def main(src, dst):
    g = GLB(src); W = g.weld[g.F]; n = len(g.U); P = np.zeros((n, 3)); P[g.weld] = g.P; X = P.copy(); Q = Rot.identity(n); N0 = vnormals(P, W)
    E = np.vstack([W[:, :2], W[:, 1:], W[:, [2, 0]]]); E = np.vstack([E, E[:, ::-1]]); A = (coo_matrix((np.ones(len(E)), E.T), (n, n)).tocsr() > 0).astype(float)
    def turn(pivot, rv, w):
        nonlocal X, Q
        r = Rot.from_rotvec(np.radians(rv)[None] * w[:, None]); X = r.apply(X - pivot) + pivot; Q = r * Q
    low = P[:, 1] < .775; ek = low[E].all(1); _, lab = connected_components(coo_matrix((np.ones(ek.sum()), E[ek].T), (n, n)), directed=False)
    arms = np.zeros(n, bool); fore = {}; pinch = {}
    for s, o in POSE.items():
        big = [i for i in np.unique(lab[low]) if (lab == i).sum() > 300 and P[lab == i, 0].mean() * s > .13]; assert len(big) == 1, big
        arm = lab == big[0]; arms |= arm; fore[s] = arm & (P[:, 1] < .70); c = lambda y: P[arm & (np.abs(P[:, 1] - y) < .008)].mean(0)
        el, wr, up = c(.722), c(.565), c(.765); ax = unit((wr - up)[None])[0]; sh = el - unit((c(.70) - c(.77))[None])[0] * .195; sh[2] = P[(np.abs(P[:, 1] - .90) < .01) & (P[:, 0] * s > .12), 2].mean()
        t = (P - sh) @ unit((el - sh)[None])[0]; side = P[:, 0] * s                                  # distance down the arm
        one = arm | ((t > .070) & (side > .128)); zero = ~arm & ((side < .088) | (P[:, 1] > .955) | (P[:, 1] < .775)); free = ~(one | zero)
        L = diags(np.asarray(A.sum(1)).ravel()) - A; w = one.astype(float); w[free] = spsolve(L[free][:, free].tocsc(), -L[free][:, one] @ np.ones(one.sum())); w = np.clip(w, 0, 1)
        print("side", s, "shoulder", sh.round(3), "elbow", el.round(3), "wrist", wr.round(3), "free", free.sum())
        tip = arm & (P[:, 1] < .480); q = tip[E].all(1); _, fl = connected_components(coo_matrix((np.ones(q.sum()), E[q].T), (n, n)), directed=False)      # fingers curl towards the palm, thumb stays
        for i in np.unique(fl[tip]):
            m = tip & (fl == i)
            if m.sum() > 40: pinch.setdefault(s, {})['finger' if P[m, 1].min() < .44 else 'thumb'] = m
            if m.sum() > 60 and P[m, 1].min() < .44:
                for y0, a in ((.440, o["curl"][1]), (.468, o["curl"][0])): r = m & (np.abs(P[:, 1] - y0) < .006); turn(P[r].mean(0) - A3(s * .003, 0, 0), A3(0, 0, -s * a), m * ss(y0 + .011, y0 - .010, P[:, 1]))
        ua = unit((el - sh)[None])[0]; fa = unit((wr - el)[None])[0]; Rs = align(ua, o["upper"]); fd = unit(Rs.inv().apply(o["fore"])[None])[0]; Re = align(fa, fd); d = unit((fd - fa * (fd @ fa))[None])[0]; f = (P - el) @ fa
        want = unit((A3(.06, .70, .17) - A3(*((-.38, .90, .10) if s < 0 else (.31, .64, .20))))[None])[0]; have = (Rs * Re).apply(A3(0, 0, 1)); fw = unit(o["fore"][None])[0]      # thumb side of the fist faces along the web line
        h, w0 = have - fw * (have @ fw), want - fw * (want @ fw); roll = np.degrees(np.arctan2(np.cross(h, w0) @ fw, h @ w0)); print("side", s, "bend %.0f roll %.0f" % (np.degrees(Re.magnitude()), roll)); roll = np.clip(roll, -75, 75)
        turn(wr, o["wrist"], arm * ss(-.018, .022, (P - wr) @ fa)); turn(el, fa * roll, arm * (.45 * ss(-.03, .03, f) + .55 * ss(.03, .15, f)))
        turn(el + d * .012, np.degrees(Re.as_rotvec()), arm * ss(-.027, .027, f)); turn(sh, np.degrees(Rs.as_rotvec()), w)
    y = P[:, 1]
    body = np.where(arms, 1, ss(.60, .84, y)); turn(A3(0, .66, -.005), CHEST, body); turn(A3(0, .975, -.02), HEAD, np.where(arms, 0, ss(.955, 1.005, y)))
    leg = ~arms; k = ss(.03, -.03, P[:, 0]) * leg; down = ss(.50, .02, y)                                   # right foot steps forward, knee eases, hips shift over the left leg
    X[:, 2] += k * STEP * down + k * .014 * np.exp(-((y - .30) / .09) ** 2) - (1 - k) * leg * STEP * .45 * down; X[:, 0] += np.where(arms, 1, ss(.0, .55, y)) * .010 - k * .012 * ss(.45, .03, y)
    X[:, 1] -= X[:, 1].min(); N1 = vnormals(X, W); R = Q[g.weld]; a, b = R.apply(N0[g.weld]), N1[g.weld]; v = np.cross(a, b); l = np.linalg.norm(v, axis=1); ang = np.arctan2(l, (a * b).sum(1)); fix = Rot.from_rotvec(v / np.maximum(l, 1e-9)[:, None] * ang[:, None]); M = fix * R
    from scipy.spatial import cKDTree
    mid = np.vstack([X, X[E].mean(1)]); torso = ~arms & (y < .95) & ((y < .775) | (np.abs(P[:, 0]) < .112)); em = np.r_[torso, torso[E].all(1)]          # torso, waist and legs, without the upper arms
    for s, f in fore.items():
        dist = cKDTree(mid[em]).query(X[f])[0].min() * 1000; print("forearm/hand to body clearance, side %d: %.0f mm" % (s, dist)); assert dist >= 65
    g.P = X[g.weld].astype(np.float32); g.N = unit(M.apply(g.N)).astype(np.float32); T = M.apply(g.T[:, :3]); T = unit(T - g.N * (T * g.N).sum(1, keepdims=True)); g.T = np.c_[T, g.T[:, 3]].astype(np.float32)
    hand = {}
    for s, q in pinch.items():                                                                   # the web is held where thumb and fingers come closest
        a, b = X[q["thumb"] & (P[:, 1] < .474)], X[q["finger"]]; dd, i = cKDTree(b).query(a); k = np.argsort(dd)[:12]; hand[s] = (a[k].mean(0) + b[i[k]].mean(0)) / 2; print("pinch gap mm", (dd[k].mean() * 1000).round(1))
    print("hands", hand)
    print("folded before unfold", g.folded().sum()); print("unfold", g.unfold()); prop(g, hand); g.save(dst); print("DONE")
if __name__ == "__main__": main(*sys.argv[1:3])
