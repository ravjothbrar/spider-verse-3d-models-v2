#!/usr/bin/env python3
"""Reproducible refinement of models/indian_spiderman.glb (geometry clean-up + full procedural repaint).

    git show bb14404:models/indian_spiderman.glb > /tmp/in.glb
    python3 pipeline/chars/indian_spiderman/refine.py [in.glb] [out.glb]      (defaults: that commit -> models/)

Topology and UVs are untouched. Vertices: seams, stale reliefs and scan dents on torso/shoulders/arms/legs are removed with
a masked bi-Laplacian solve, the loose jaw-to-neck struts are tucked inside the neck, toes are sculpted. Maps: everything
is painted analytically in object space (signed distances with texel-wide anti-aliasing), so UV seams never show.
"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "pipeline"))
from glbio import GLB, unit

XC = -.0042                                  # symmetry plane
CUT = .82                                   # just below both armpits
PIV = {-1: (-.122, .876), 1: (.114, .876)}   # shoulder pivots; arms are abducted by 13 degrees
def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def win(a, b, x, f): return ss(a - f, a + f, x) * (1 - ss(b - f, b + f, x))


def arm_frame(p, s):
    """Arm-local (outward x, y) with the 13 degree abduction undone; s = -1 right arm (-X), +1 left."""
    a = np.radians(13) * -s; dx, dy = p[:, 0] - PIV[s][0], p[:, 1] - PIV[s][1]
    return (np.cos(a) * dx - np.sin(a) * dy + PIV[s][0]) * s, np.sin(a) * dx + np.cos(a) * dy + PIV[s][1]


def arm_world(q, s):
    """Inverse of arm_frame for (x, y, z) points."""
    a = np.radians(13) * -s; u, v = q[:, 0] * s - PIV[s][0], q[:, 1] - PIV[s][1]
    return np.stack([np.cos(a) * u + np.sin(a) * v + PIV[s][0], -np.sin(a) * u + np.cos(a) * v + PIV[s][1], q[:, 2]], 1)


def is_arm(U, E):
    """Welded vertices belonging to the arms (loose pieces once everything above the armpit is cut away)."""
    from scipy.sparse.csgraph import connected_components
    k = (U[E, 1] < CUT).all(1); _, l = connected_components(coo_matrix((np.ones(k.sum()), (E[k, 0], E[k, 1])), (len(U),) * 2), directed=False)
    b = l[np.argmin(np.abs(U - [0, .7, .06]).sum(1))]; low = U[:, 1] < CUT; out = np.zeros(len(U), int)
    lat = low & (l != b) & (np.abs(U[:, 0]) > .1); out[lat] = np.sign(U[lat, 0]); return out


def rebuild(g, P, UV, F):
    """Replace the vertex and index buffers of the single primitive and refresh the weld table."""
    P, UV = P.astype(np.float32), UV.astype(np.float32); T = np.zeros((len(P), 4), np.float32); at = g.prim["attributes"]
    a, b, c = (UV[F[:, i]].astype(float) for i in range(3)); d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    v = np.zeros(len(P)); [np.add.at(v, F[:, i], d) for i in range(3)]; T[:, 3] = np.where(v > 0, -1, 1)
    for i, X in ((at["POSITION"], P), (at["NORMAL"], P), (at["TEXCOORD_0"], UV), (at["TANGENT"], T), (g.prim["indices"], F.reshape(-1, 1).astype(np.uint32))):
        a = g.j["accessors"][i]; a["count"] = len(X); a["byteOffset"] = 0; a["componentType"] = 5125 if X.dtype == np.uint32 else 5126
        assert sum(q["bufferView"] == a["bufferView"] for q in g.j["accessors"]) == 1; g.views[a["bufferView"]] = bytearray(X.tobytes())
    g.UV, g.F, g.T = UV, F.astype(np.int64), T; g.U, i = np.unique(P, axis=0, return_inverse=True); g.weld = i.reshape(-1); g.P = P; g.N = np.zeros_like(P); g.set_positions(P)


def reatlas(g):
    """Fresh low-stretch charts for the finished surface (every map is repainted anyway); the head gets 1.35x density. Needs `pip install xatlas`."""
    import xatlas
    U = g.U.astype(float); W = g.weld[g.F]; V = 40 * U * (1 + .35 * ss(.980, .995, U[:, 1]))[:, None]  # x40: xatlas drops faces under a fixed area
    at = xatlas.Atlas(); at.add_mesh(V.astype(np.float32), W.astype(np.uint32))
    c, p = xatlas.ChartOptions(), xatlas.PackOptions(); c.max_cost = 4.; c.max_iterations = 2; p.padding = 7; p.resolution = 4096; p.create_image = False; at.generate(c, p); v, f, uv = at[0]
    assert at.atlas_count == 1 and (v[f] == W).all(); print(f"atlas: {at.chart_count} charts, {at.utilization:.0%} used, {25 * max(at.width, at.height) / 4096 / at.texels_per_unit:.2f} mm per 4K texel")
    v = v.astype(np.int64); assert not (np.abs(uv).sum(1) == 0)[f].all(1).any()
    q = uv * [at.width, at.height] / max(at.width, at.height) if uv.max() <= 1 else uv / max(at.width, at.height); rebuild(g, U[v], q, f.astype(np.int64)); arm = np.zeros(len(g.U), g.arm.dtype); soft = np.zeros(len(g.U), bool); arm[g.weld] = g.arm[v]; soft[g.weld] = g.soft[v]; g.arm, g.soft = arm, soft


def ear_d(p): return np.hypot((p[:, 2] + .0190 + .15 * (p[:, 1] - 1.048)) / .0175, (p[:, 1] - 1.0485) / .0320)      # elliptic distance around the ear


def remesh_patches(g):
    """The only topology edit: leftover tunnels/handles that no smoothing can close (loose jaw-to-neck struts, collar cord,
    armpit scars, nape) are cut out and re-filled with a disc of similar triangles; the discs get unused atlas space."""
    from scipy.sparse.csgraph import connected_components
    U, W, F = g.U.astype(float), g.weld[g.F], g.F; n = len(U); x, y, z = U.T; sx = np.abs(x - XC)
    th = np.degrees(np.arctan2(x - XC, z))
    cord = np.interp(th, [2, 10, 20, 40, 60, 75, 90], [.937, .944, .949, .957, .963, .968, .973])
    ball = lambda c, r: np.linalg.norm(U - c, axis=1) < r
    strut = (y > .9735) & (y < .9945) & (sx > np.where(z > .005, .029, .0335)) & (z > -.006) & (z < .022)
    cut = [strut, (np.abs(y - cord) < .0065) & (th > -4) & (th < 78) & (y < .972), ball([.004, .965, -.052], .011),
           ball([.102, .782, -.021], .016) & (x < .1125), ball([-.113, .792, -.02], .016) & (x > -.1225), ball([-.035, .974, .001], .007), ball([.034, .974, .001], .007), ball([.183, .785, -.006], .008), (x < -.03) & (ear_d(U) < 1)]
    q = np.any(cut, 0); dead = q[W].any(1)
    while True:                                              # keep the big component, make every boundary loop simple
        w = W[~dead]; l = connected_components(coo_matrix((np.ones(2 * len(w)), (np.r_[w[:, 0], w[:, 1]], np.r_[w[:, 1], w[:, 2]])), (n, n)), directed=False)[1]
        isl = ~dead & (l[W[:, 0]] != np.bincount(l[w[:, 0]]).argmax()); dead |= isl; w = W[~dead]
        de = np.concatenate([w[:, :2], w[:, 1:], w[:, [2, 0]]]); key = de[:, 0] * n + de[:, 1]; rev = de[:, 1] * n + de[:, 0]
        b = de[~np.isin(key, rev)]; c = np.bincount(b[:, 0], minlength=n)
        if not (c > 1).any(): break
        dead |= (c > 1)[W].any(1)
    nxt = dict(b); loops = []
    while nxt:
        v = next(iter(nxt)); L = []
        while v in nxt: L.append(v); v = nxt.pop(v)
        loops.append(L)
    P, UV, NF, k0 = [g.P.astype(float)], [g.UV.astype(float)], [F[~dead]], len(g.P)
    for L in loops:                                          # concentric rings towards the centroid, evened out by a Laplace solve
        q = U[L[::-1]]; m = len(L); c = q.mean(0); r = q - c; per = np.linalg.norm(r - np.roll(r, -1, 0), axis=1)
        N = unit(np.cross(r, np.roll(r, -1, 0)).sum(0)); sv, ax = np.linalg.svd(r - np.outer(r @ N, N), full_matrices=False)[1:]
        half = sv[:2] * np.sqrt(2 / m); ear = c[1] > 1; nr = max(1, min(9 if ear else 4, round(half[1] / per.mean() * 1.1))); t = ax[0]; b_ = np.cross(N, t)
        i = np.arange(m); k = (i + 1) % m; D = []
        for a in range(nr): o_, p_ = a * m, (a + 1) * m; D += [np.stack([o_ + i, o_ + k, p_ + k], 1), np.stack([o_ + i, p_ + k, p_ + i], 1)]
        last = nr * m; D = np.concatenate(D + [np.stack([last + i, last + k, np.full(m, last + m)], 1)]); nv = last + m + 1
        A = np.zeros((nv, nv))
        for e in range(3): A[D[:, e], D[:, (e + 1) % 3]] = A[D[:, (e + 1) % 3], D[:, e]] = 1
        G = np.diag(A.sum(1)) - A; X = np.zeros((nv, 3)); X[:m, :3] = q
        X[m:] = np.linalg.solve(G[m:, m:], -G[m:, :m] @ X[:m])
        if ear:                                              # the mask has no ear in the reference: continue the curved side of the head
            f = np.stack([np.arctan2(q[:, 0] - XC, q[:, 2]) % (2 * np.pi), np.hypot(q[:, 0] - XC, q[:, 2])], 1); f = np.linalg.solve(G[m:, m:], -G[m:, :m] @ f)
            X[m:, 0], X[m:, 2] = XC + np.sin(f[:, 0]) * f[:, 1], np.cos(f[:, 0]) * f[:, 1]
        print(f"patch: loop {m}, {len(D)} tris, {2e3 * half[0]:.0f}x{2e3 * half[1]:.0f} mm")
        P.append(X); UV.append(np.zeros((nv, 2))); NF.append(D + k0); k0 += nv
    P, UV, F = np.concatenate(P).astype(np.float32), np.concatenate(UV).astype(np.float32), np.concatenate(NF)
    use, inv = np.unique(F, return_inverse=True); P, UV, F = P[use], UV[use], inv.reshape(-1, 3)
    rebuild(g, P, UV, F)


# sash top edge and dhoti hem piping, traced on the sculpt: angle about the vertical axis (deg, 0 = front, + = +X), height
SASH = np.array([(-180, .657), (-145, .665), (-115, .674), (-90, .677), (-65, .676), (-30, .662), (-12, .656), (0, .653), (10, .659), (26, .666),
                 (50, .6735), (70, .679), (90, .6805), (105, .679), (120, .673), (145, .667), (165, .6605), (180, .657)])
HEM = {1: [(31, .478), (38, .44), (45, .41), (55, .375), (63, .35), (72, .332), (85, .319), (97, .3135), (110, .316), (120, .322), (130, .34), (140, .38), (147, .41), (155, .45), (162, .475)],
       -1: [(31, .478), (40, .44), (48, .40), (57, .363), (67, .34), (80, .323), (97, .3125), (110, .315), (122, .324), (135, .349), (145, .39), (152, .425), (164, .475)]}
def angle(p): return np.degrees(np.arctan2(p[:, 0] - XC, p[:, 2]))
def sash_y(p): return np.interp(angle(p), *SASH.T)
def seg_dist(q, pts):
    """Distance of 2D points q to the polyline pts (columns x, y[, half width -> signed distance])."""
    pts = np.asarray(pts, float); d = np.full(len(q), 1e9)
    for a, b in zip(pts[:-1], pts[1:]):
        e = b[:2] - a[:2]; t = np.clip(((q - a[:2]) @ e) / max(e @ e, 1e-18), 0, 1); r = np.linalg.norm(q - a[:2] - t[:, None] * e, axis=1)
        d = np.minimum(d, r - (a[2] + t * (b[2] - a[2]) if len(a) > 2 else 0))
    return d
def hem_dist(p):
    """Unsigned distance to the hem piping axis; arc length uses the local radius."""
    th = angle(p); d = np.full(len(p), 1e9); r = np.radians(1) * .098
    for s_ in (1, -1):
        k = th * s_ > 0; d[k] = seg_dist(np.stack([th[k] * s_ * r, p[k, 1]], 1), [(a * r, b) for a, b in HEM[s_]])
    return d


def vnormal(U, W):
    fn = np.cross(U[W[:, 1]] - U[W[:, 0]], U[W[:, 2]] - U[W[:, 0]]); N = np.zeros_like(U)
    for k in range(3): np.add.at(N, W[:, k], fn)
    return N


TOE = np.array([.0185, .0015, -.0095, -.0195, -.0285, -.037])      # toe borders across the foot (medial +), relative to the foot axis
def foot(p): s_ = np.sign(p[:, 0] - XC); return -(np.abs(p[:, 0] - XC) - .0605), p[:, 2]
def toes(p):
    """toe mask, 0 (toe centre) .. 1 (gap between toes), distance to the toe base line."""
    a, z = foot(p); c = a; base = .092 - .5 * np.maximum(-a, 0) - .1 * np.maximum(a, 0)
    k = np.clip((z - .09) / .03, 0, 1)[:, None]; b = TOE * (1 - .35 * k) - .004 * k
    i = np.clip((c[:, None] < b).sum(1) - 1, 0, 4); n_ = np.arange(len(p)); hi, lo = b[n_, i], b[n_, i + 1]
    return ss(-.002, .004, z - base) * (p[:, 1] < .06), np.clip(np.abs(c - (hi + lo) / 2) / ((hi - lo) / 2), 0, 1), z - base


def geometry(g):
    U = g.U.astype(float).copy(); W = g.weld[g.F]; n = len(U)
    E = np.unique(np.sort(np.concatenate([W[:, :2], W[:, 1:], W[:, ::2]]), 1), axis=0)
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    L = diags(1 / np.asarray(A.sum(1)).ravel()) @ A - diags(np.ones(n))
    area = np.zeros(n); tri = U[W]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); Nv = np.zeros((n, 3))
    for k in range(3): np.add.at(area, W[:, k], np.linalg.norm(fn, axis=1) / 6); np.add.at(Nv, W[:, k], fn)
    for k in range(8): Nv = unit(unit(Nv) + .8 * (L @ unit(Nv)))
    smooth = lambda U, lam, d=np.ones(n): splu((diags(d) + L.T @ diags(lam) @ L).tocsc()).solve(d[:, None] * U)
    def fit(Q, N0, R, T, NT, aT, scale, k):
        """Robust local quadric at query points Q (normals N0, radii R) over the cloud T: returns signed offset along N0 and
        the fitted normal. Narrow grooves, folds and thin reliefs are outliers, so the fit closes over them."""
        D, J = cKDTree(T).query(Q, k=k, workers=2); R = R[:, None]
        t = unit(np.cross(N0, np.where(np.abs(N0[:, 1:2]) > .9, [[1., 0, 0]], [[0., 1, 0]]))); b = np.cross(N0, t)
        q = T[J] - Q[:, None]; u, v, h = (np.einsum("ijk,ik->ij", q, e) for e in (t, b, N0)); u, v = u / R, v / R
        base = aT[J] * np.maximum(1 - (D / R) ** 2, 0) ** 2 * ((NT[J] * N0[:, None]).sum(2) > .5) * (np.abs(h) < .45 * R) + 1e-14
        X = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1); r = 0 * h
        for s in (0, 4, 2, 1, 1, 1):
            c = base / (1 + (r / (scale * s)) ** 2) ** 1.5 if s else base
            M = np.einsum("ijk,ij,ijl->ikl", X, c, X); M += np.einsum("ikk->i", M)[:, None, None] * 1e-7 * np.eye(6)
            K = np.linalg.solve(M, np.einsum("ijk,ij,ij->ik", X, c, h)[..., None])[..., 0]; r = h - np.einsum("ijk,ik->ij", X, K)
        return np.clip(K[:, 0], -.008, .008), unit(N0 - (K[:, 1:2] * t + K[:, 2:3] * b) / R)
    x, y, z = U.T; sx = np.abs(x - XC); arm = g.arm = is_arm(U, E)
    ya = np.where(x < 0, arm_frame(U, -1)[1], arm_frame(U, 1)[1])
    lam, w, rad = np.full(n, .12), np.zeros(n), np.full(n, .012)
    def region(m, r, l):
        nonlocal lam, w, rad
        lam = np.maximum(lam, m * l); rad = np.where(m > w, r, rad); w = np.maximum(w, m)
    armband = win(.7705, .8225, ya + .07 * z, .0035) * (arm != 0)
    region(ss(.002, .008, y - sash_y(U)) * (1 - ss(.968, .982, y)) * (1 - armband) * ((arm == 0) | (ya > .8)), .022, 12)
    region(win(.962, .984, y, .004) * (z < .024) * (sx < .05), .02, 10)
    region((arm != 0) * np.where(x < 0, win(.640, .772, ya - .3 * z, .003), win(.572, .772, ya - .3 * z, .003)), .02, 8)
    region(win(.139, .294, y, .004) * (z < .05), .016, 8)
    lam = np.maximum(lam, (1 - ss(.046, .052, y)) * 20); lam = np.maximum(lam, 1.5 * (1 - ss(.005, .010, hem_dist(U))) * (z < .066) * (arm == 0))
    rad = np.where((w > .5) & (y > .6) & (y < .93) & (sx < .1) & (arm == 0), .034, rad); lam[y > 1.0] = np.where((z > -.01) & (np.hypot(x - XC, z) < .085) & (y < 1.095), 1.5, .05)[y > 1.0]
    fq = face_uv(U); lam = np.where((z > .02) & (y > 1.02) & (np.abs(poly_sd(fq, deg(EYE)) - .001) < .0045), 5., lam)
    region((x < -.03) * (1 - ss(1.12, 1.35, ear_d(U))) * (1 - ss(1.080, 1.086, y)) * (1 - ss(.069, .071, np.hypot(x - XC, z))), .026, 12)
    region(win(.990, 1.0035, y, .003) * (sx > .026) * (sx < .062) * win(-.004, .042, z, .005) * (arm == 0), .016, 8)
    i = np.nonzero(w > .01)[0]; N1 = Nv.copy(); raw = unit(vnormal(U, W)); U0 = U.copy()
    for k in range(2):
        o, N1[i] = fit(U[i], N1[i], rad[i], U, N1, area, .0005, 110); U = U.copy(); U[i] += N1[i] * (o * w[i])[:, None]
    # vertices that sat in grooves/folds are discarded and re-filled evenly, then everything is put back on the clean surface
    good = np.ones(n, bool); good[i] = (np.abs(((U - U0)[i] * N1[i]).sum(1)) < .0012) & ((raw[i] * N1[i]).sum(1) > .88)
    bad = (w > .5) & ((A @ (~good).astype(float)) + ~good > .5); T, NT, aT = U[~bad], N1[~bad], area[~bad]
    ring = lambda q, c=.5: (w > .5) & ((A @ q.astype(float)) + q > c)
    for k in range(5):
        U = smooth(U, np.where(w > .5, np.maximum(lam, bad * 12.), 0), np.where(bad, 1e-4, 1.)); m = np.minimum(w * 1.5, 1)[:, None]
        for _ in range(3): U = U + .5 * m * (L @ U)
        j = cKDTree(T).query(U[i], k=8)[1]; o, Nq = fit(U[i], unit(NT[j].sum(1)), np.full(len(i), .020), T, NT, aT, .001, 80); U[i] += Nq * (o * w[i])[:, None]
        Ns = Nv.copy(); Ns[i] = Nq; fn = unit(np.cross(U[W[:, 1]] - U[W[:, 0]], U[W[:, 2]] - U[W[:, 0]]))
        flip = (fn * unit(Ns[W].sum(1))).sum(1) < .75; q = np.zeros(n, bool); q[W[flip].ravel()] = 1; bad = ring(ring(q)); print("refill", bad.sum())
    U = smooth(U, np.where(w > .5, np.maximum(lam * 2, 3), lam))
    # neck and collar base: a low-order surface r(angle, y) about the neck axis replaces cords, seams and patch wrinkles
    def neck_uv(P): return np.arctan2(P[:, 0] - XC, P[:, 2] + .022), P[:, 1], np.hypot(P[:, 0] - XC, P[:, 2] + .022)
    def basis(t, y_): q = (y_ - .970) / .02; return np.stack([np.cos(k * t) * q ** j for k in range(5) for j in range(4 if k < 3 else 3)], 1)
    t, yy, r = neck_uv(g.U.astype(float)); k = (yy > .950) & (yy < .996) & (r < np.where(yy > .970, .045, .075)); B, c = basis(t[k], yy[k]), np.ones(k.sum())
    for _ in range(12): K = np.linalg.lstsq(B * c[:, None], r[k] * c, rcond=None)[0]; c = 1 / (1 + ((B @ K - r[k]) / .001) ** 2)
    t, yy, r = neck_uv(U); f = basis(t, yy) @ K; k = win(.955, .989, yy, .004) * (np.abs(r - f) < .013) * (r < .054)
    for _ in range(12):
        U = U + .5 * np.minimum(k * 2, 1)[:, None] * (L @ U); t, yy, r = neck_uv(U); f = basis(t, yy) @ K
        q = (k * (f / np.maximum(r, 1e-6) - 1))[:, None]; U[:, [0, 2]] += q * (U[:, [0, 2]] - [XC, -.022])
    # blend band between the neck surface and the chest: re-solved as one smooth sheet
    t, yy, r = neck_uv(U); m = win(.932, .974, yy, .005) * (1 - ss(.38, .62, np.abs(t - .08))) * (r < .075) * (U[:, 1] < .98); U = smooth(U, 60. * m, 1 - .995 * np.minimum(m * 2, 1)); w = np.maximum(w, m)
    for _ in range(3):
        t, yy, r = neck_uv(U); m = win(.948, .973, yy, .004) * (1 - ss(.9, 1.2, np.abs(t))) * (r < .055); j = np.nonzero(m > .01)[0]; Nn = unit(vnormal(U, W)); o, Nq = fit(U[j], unit(Nn[j] + (A @ Nn)[j]), np.full(len(j), .016), U, Nn, np.ones(n) * 1e-6, .0004, 160)
        U = U.copy(); U[j] += Nq * (o * m[j])[:, None]; U = U + .3 * m[:, None] * (L @ U)
    # leftover folded slivers on otherwise smooth cloth: relax just those vertices
    for _ in range(40):
        fn = np.cross(U[W[:, 1]] - U[W[:, 0]], U[W[:, 2]] - U[W[:, 0]]); q = np.zeros(n, bool); q[W[((unit(fn) * unit(unit(vnormal(U, W))[W].sum(1))).sum(1) < .45) & (np.maximum(w, k)[W] > .4).any(1)]] = 1
        if not q.any(): break
        U = U + .5 * q[:, None] * (L @ U)
    print("folded left", q.sum())
    # toes: rounded lobes pressed into the shoe tip
    y0 = U[:, 1].min(); U[:, 1] -= y0; toe, lobe = toes(U)[:2]; Nv = unit(vnormal(U, W)); U -= Nv * (.0012 * toe * lobe ** 3 * ss(.0, .004, U[:, 1]))[:, None]
    g.soft = np.maximum(w, k) > .4
    U[:, 1] -= U[:, 1].min(); return U


# ---------------------------------------------------------------- painting
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.
RED, RED_D, RED_L = rgb("#D8381F"), rgb("#8E1A16"), rgb("#EC5A34")
BLUE, BLUE_D, BLUE_L = rgb("#3F7FC6"), rgb("#27599C"), rgb("#7DB3DC")
NAVY, NAVY_D, NAVY_L = rgb("#213A90"), rgb("#13256A"), rgb("#4064B8")
CREAM, CREAM_D = rgb("#FFF6DC"), rgb("#E9CF93")
PURPLE, PURPLE_D = rgb("#561E62"), rgb("#351245")
GOLD, GOLD_L, GOLD_D = rgb("#F0AE3C"), rgb("#FFD983"), rgb("#8A2C10")
TEAL, HAIR, HAIR_P, BROWN = rgb("#4FA39B"), rgb("#0D090F"), rgb("#55286B"), rgb("#8C4A22")
AA = .0003                                   # half width of every painted edge (~1 texel of the 4K atlas)

# spider emblem, x = distance from the centre line (m), y; third column = half width. Measured on the reference.
EMB = [np.array(q) for q in (
    [(.026, .9075, .0024), (.033, .8985, .0022), (.049, .889, .0017), (.066, .8835, .0016), (.0785, .8805, .0022)],               # upper outer leg: thin arm,
    [(.0785, .8795, .0052), (.0735, .862, .0049), (.0675, .8405, .0042), (.0605, .8165, .0030)],                                    # thick shin,
    [(.0625, .8135, .0010), (.052, .8165, .0017), (.036, .8180, .0019), (.022, .8145, .0018), (.0085, .8065, .0009)],               # thin thigh
    [(.0135, .9055, .0029), (.0165, .8975, .0024), (.0235, .8865, .0016), (.035, .8745, .0014), (.0475, .8675, .0016)],             # upper inner leg
    [(.0490, .8665, .0046), (.0485, .8535, .0046), (.0440, .8315, .0034)], [(.0445, .8300, .0016), (.030, .8275, .0017), (.017, .8195, .0016), (.0065, .8075, .0008)],
    [(.0105, .7985, .0026), (.0165, .7905, .0021), (.0305, .7805, .0016), (.048, .7730, .0014), (.0640, .7700, .0010)],             # lower outer leg
    [(.0600, .7685, .0046), (.0530, .7510, .0045), (.0420, .7310, .0038), (.0310, .7120, .0033), (.0258, .6950, .0027), (.0228, .6700, .0022), (.0215, .6450, .0020)],
    [(.0105, .7985, .0026), (.0118, .7870, .0020), (.0175, .7730, .0014), (.0290, .7575, .0014)],                                   # lower inner leg
    [(.0300, .7550, .0042), (.0245, .7400, .0041), (.0175, .7230, .0034), (.0128, .7050, .0029), (.0112, .6800, .0023), (.0105, .6450, .0020)])]


def spline(q, m=7):
    """Catmull-Rom subdivision of a control polyline."""
    q = np.asarray(q, float); a = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]]); t = np.arange(m)[:, None] / m; o = []
    for p0, p1, p2, p3 in zip(a[:-3], a[1:-2], a[2:-1], a[3:]): o.append(.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return np.concatenate(o + [q[-1:]])
EMB = [spline(q * [1, 1, 1.28], 5) for q in EMB]
def poly_sd(q, v):
    """Signed distance to a closed polygon (negative inside)."""
    v = np.asarray(v, float); d = seg_dist(q, np.concatenate([v, v[:1]])); a, b = v, np.roll(v, -1, 0); c = np.zeros(len(q), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1: c ^= ((y0 > q[:, 1]) != (y1 > q[:, 1])) & (q[:, 0] < x0 + (q[:, 1] - y0) * (x1 - x0) / (y1 - y0))
    return np.where(c, -d, d)
def fill(d, e=AA): return 1 - ss(-e, e, d)
def line(d, w, e=AA): return 1 - ss(w - e, w + e, np.abs(d))
def mix(c, col, m): return c + (col - c) * m[:, None]
def lattice(u, v, p):
    """45-degree halftone lattice, 1 at dot centres, -1 between."""
    return np.cos(2 * np.pi * u / p) * np.cos(2 * np.pi * v / p)
def noise(p, f, seed=0):
    r = np.random.default_rng(seed); o = 0
    for k in range(7): d = unit(r.normal(size=3)); o = o + np.sin((p * f) @ d * (1 + .37 * k) + r.uniform(0, 6.3) + 1.7 * np.sin((p * f) @ unit(r.normal(size=3)) * .8 + r.uniform(0, 6.3)))
    return o / 4


def emblem_sd(q):
    """Signed distances (white strokes, blue cut-outs) of the chest spider at (|x|, y)."""
    d = np.full(len(q), 1e9)
    for e in EMB: d = np.minimum(d, seg_dist(q, e))
    d = np.minimum(d, seg_dist(q, spline([(.0, .925, .0005), (.0, .900, .0009), (.0, .880, .0014), (.0, .868, .0024)])))     # thread
    arch = lambda k, dy=0: spline([(0, .8720 - (1 - k) * .017 + dy), (.0085 * k, .8665 - (1 - k) * .018 + dy), (.0190 * k, .8550 - (1 - k) * .014 + dy), (.0275 * k, .8365 - (1 - k) * .004 + dy)], 6)
    base = [(.0155, .8285), (.0065, .8175), (0, .8105)]
    body = np.concatenate([arch(1), base]); mirror = lambda v: np.concatenate([v, (v * [-1, 1])[::-1][1:-1]])
    d = np.minimum(d, poly_sd(q, mirror(body)))
    cut = np.full(len(q), 1e9); ring = seg_dist(q, arch(.72)); inner = poly_sd(q, mirror(np.concatenate([arch(.76), [(.0125, .8300), (.0055, .8215), (0, .8155)]])))
    cut = np.minimum(cut, np.maximum(ring - .0017, inner))                                                                        # blue arch between two white ones
    cut = np.minimum(cut, poly_sd(q, mirror(np.concatenate([spline([(0, .8500), (.0052, .8435), (.0074, .8350)]), [(.0036, .8285), (0, .8195)]]))))   # core
    cut = np.minimum(cut, seg_dist(q, spline([(.0092, .8490, .0009), (.0134, .8400, .0017), (.0118, .8300, .0008)])))
    drop = poly_sd(q, mirror(np.concatenate([spline([(0, .8005), (.0030, .7945), (.0085, .7855), (.0062, .7775), (0, .7735)])]))); d = np.minimum(d, drop)
    cut = np.minimum(cut, seg_dist(q, spline([(.0008, .7925, .0004), (.0040, .7865, .0011), (.0012, .7795, .0005)])))
    return d, cut


# face, right half: angle about the head axis (deg, 0 = nose), y
EYE = np.array([(66, 1.083), (60, 1.0795), (50, 1.0745), (40, 1.0705), (30, 1.0644), (22, 1.060), (17, 1.055), (13, 1.046), (10.5, 1.037), (9.3, 1.029),
                (15, 1.0285), (22, 1.029), (30, 1.0305), (37, 1.034), (45, 1.042), (52, 1.051), (58, 1.061), (62, 1.070)])
WHITE = np.array([(63.5, 1.0797), (47, 1.0672), (37.5, 1.0597), (27.5, 1.0590), (15.0, 1.0325), (30, 1.0447), (39.6, 1.0505), (49.0, 1.0487), (53.2, 1.0600)])
BROW = np.array([(58, 1.0955, .0012), (54, 1.0885, .0016), (45, 1.0850, .0020), (30, 1.0838, .0024), (20, 1.0805, .0028), (13, 1.0725, .0026), (8.6, 1.060, .0019), (6.3, 1.045, .0013), (5.6, 1.032, .0006)])
SWOOSH = np.array([(74, 1.0440, .0030), (68, 1.0432, .0036), (62.5, 1.0370, .0034), (60, 1.0260, .0033), (57, 1.0160, .0038), (50, 1.0095, .0042), (40, 1.0065, .0041), (30, 1.0078, .0032), (22, 1.0112, .0021), (14, 1.0165, .0006)])
LOWER = np.array([(72, .90), (72, 1.0365), (63, 1.0400), (56, 1.0330), (45, 1.0252), (30, 1.0212), (18, 1.0222), (9, 1.0268), (4, 1.0310), (0, 1.0325), (-9, 1.032), (-9, .90)])
HAIRLINE = np.array([(0, 1.099), (12, 1.0955), (20, 1.095), (28, 1.097), (38, 1.099), (50, 1.101), (58, 1.099), (66, 1.091), (72, 1.0885), (80, 1.0885), (90, 1.082), (105, 1.079),
                     (120, 1.0765), (132, 1.072), (150, 1.073), (160, 1.0705), (170, 1.068), (180, 1.062)])
def face_uv(p):
    """(arc length from the nose line, y) with the local head radius ~66 mm; right and left halves folded together."""
    return np.stack([np.abs(np.radians(angle(p))) * .066, p[:, 1]], 1)
def deg(a): a = np.array(a, float); a[:, 0] *= np.pi / 180 * .066; return a


def corner_normals(P, F, soft):
    """Per-corner normals with crease splitting (ridges stay crisp, slivers do not streak); fully smooth where soft."""
    n = P.max() if False else F.max() + 1; fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); ar = np.linalg.norm(fn, axis=1); fu = unit(fn); m = len(F)
    c = np.arange(3 * m); v = F.ravel(); o = np.argsort(v, kind="stable"); cnt = np.bincount(v, minlength=n); st = np.r_[0, np.cumsum(cnt)]
    rep = cnt[v]; a = np.repeat(c, rep); k = np.arange(rep.sum()) - np.repeat(np.cumsum(rep) - rep, rep); b = o[st[v[a]] + k] // 3; f = a // 3
    sf = soft[F].all(1)
    for it in range(3):
        co = (fu[f] * fu[b]).sum(1); lim = np.where(sf[f] & sf[b], .1, np.cos(np.radians(42 if it == 2 else 30))); w = ar[b] * ss(lim - .06, lim + .06, co)
        if it < 2: q = np.zeros_like(fu); [np.add.at(q[:, i], f, w * fu[b, i]) for i in range(3)]; fu = unit(q)
        else: q = np.zeros((3 * m, 3)); [np.add.at(q[:, i], a, w * fu[b, i]) for i in range(3)]
    return unit(q).reshape(m, 3, 3)


class Painter:
    """Evaluates colour / roughness / metal / height at arbitrary surface points."""
    def __init__(s, g):
        import trimesh
        s.g = g; U, W = g.U.astype(float), g.weld[g.F]; E = np.unique(np.sort(np.concatenate([W[:, :2], W[:, 1:], W[:, ::2]]), 1), axis=0); n = len(U)
        s.U, s.W, s.soft = U, W, g.soft; s.arm = g.arm; s.ray = trimesh.Trimesh(U, W, process=False).ray; s.N = unit(vnormal(U, W))
        A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); dg = np.asarray(A.sum(1)).ravel()
        h = np.asarray(A @ np.ones(n)).ravel(); el = np.zeros(n); d = np.linalg.norm(U[E[:, 0]] - U[E[:, 1]], axis=1); np.add.at(el, E[:, 0], d); np.add.at(el, E[:, 1], d); el /= h
        s.curv = ((U - (A @ U) / dg[:, None]) * s.N).sum(1) / el                          # + ridge, - groove
        for _ in range(1): s.curv = .5 * s.curv + .5 * (A @ s.curv) / dg
        s.ao = s.occlusion(64); s.ao = .5 * s.ao + .5 * (A @ s.ao) / dg
        s.axis = {}                                                                          # arm centre lines in the arm frame
        for a in (-1, 1):
            k = s.arm == a; xa, ya = arm_frame(U[k], a); b = np.arange(.44, .83, .01); i = np.digitize(ya, b); ok = [j for j in range(1, len(b)) if (i == j).sum() > 12]
            mid = lambda q, j: (q[i == j].min() + q[i == j].max()) / 2
            s.axis[a] = (b[np.array(ok) - 1] + .005, np.array([mid(xa, j) for j in ok]), np.array([mid(U[k, 2], j) for j in ok]))
        s.band = {}
        for a in (-1, 1):                                                                    # armband rim = steepest steps of the radial profile
            ps = np.radians(np.arange(0, 360, 5)); yy = np.arange(.762, .832, .0007); P_, Y_ = np.meshgrid(ps, yy); ax = s.axis[a]; c_, s_ = np.cos(P_), np.sin(P_)
            q0 = np.stack([np.interp(Y_, ax[0], ax[1]), Y_, np.interp(Y_, ax[0], ax[2])], -1); q1 = q0 + np.stack([c_, 0 * c_, s_], -1) * .055
            w0, w1 = arm_world(q0.reshape(-1, 3), a), arm_world(q1.reshape(-1, 3), a); d = unit(w0 - w1); f = s.ray.intersects_first(w1, d); q = U[W[f]]; m = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            rr = (.055 - ((q[:, 0] - w1) * m).sum(1) / (d * m).sum(1)).reshape(P_.shape); k = np.array([1, 2, 3, 2, 1.]) / 9; g_ = np.apply_along_axis(lambda v: np.convolve(np.gradient(v), k, "same"), 0, rr)
            F_ = np.stack([np.ones_like(ps), np.cos(ps), np.sin(ps), np.cos(2 * ps), np.sin(2 * ps)], 1); o = []
            for lo, hi, sg in ((.768, .803, 1), (.798, .829, -1)):
                k = (yy > lo) & (yy < hi); e = yy[k][(sg * g_[k]).argmax(0)]; w = np.ones(len(ps))
                for _ in range(12): cf = np.linalg.lstsq(F_ * w[:, None], e * w, rcond=None)[0]; w = 1 / (1 + ((e - F_ @ cf) / .0015) ** 2)
                o.append(cf)
            s.band[a] = o
        t = np.radians(np.arange(-180, 1, 4)); y = np.arange(.99, 1.10, .003); T, Y = np.meshgrid(t, y); d = np.stack([np.sin(T), 0 * T, np.cos(T)], -1).reshape(-1, 3)
        O = d * .16 + np.stack([0 * T + XC, Y, 0 * T], -1).reshape(-1, 3); f = s.ray.intersects_first(O, -d); q = U[W[f]]; m = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        r = (.16 - ((q[:, 0] - O) * m).sum(1) / (-d * m).sum(1)).reshape(T.shape); hl = np.interp(-np.degrees(t), *HAIRLINE.T) - .003
        for j in range(len(t)):                                                              # bare-skull radius, extended upwards under the hair
            k = y > hl[j]; r[k, j] = r[~k, j][-1] - .10 * (y[k] - y[~k][-1])
        s.skull = (t[::1], y, r); pts = np.array([(-a, b) for a, b in HEM[-1]][::-1] + HEM[1]); t = np.radians(pts[:, 0]); d = np.stack([np.sin(t), 0 * t, np.cos(t)], -1)
        O = d * .17 + np.stack([0 * t + XC, pts[:, 1], 0 * t], -1); f = s.ray.intersects_first(O, -d); q = U[W[f]]; m = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); s.hemr = (pts[:, 0], .17 - ((q[:, 0] - O) * m).sum(1) / (-d * m).sum(1))

    def occlusion(s, m):
        o = np.zeros(len(s.U)); r = np.random.default_rng(1); O = s.U + s.N * 4e-4
        for k in range(m):
            d = unit(s.N * 1.001 + unit(r.normal(size=s.N.shape))); f = s.ray.intersects_first(O, d); h = f >= 0; q = s.U[s.W[f]]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            with np.errstate(all="ignore"): t = ((q[:, 0] - O) * n).sum(1) / (d * n).sum(1)
            o += np.where(h, 1 - np.clip(np.nan_to_num(t, nan=0) / .09, 0, 1) ** .7, 0)
        return 1 - o / m

    def regions(s, p, arm):
        """Soft masks and the 2D cloth chart of every point."""
        from scipy.ndimage import map_coordinates
        x, y, z = p.T; sx = np.abs(x - XC); th = angle(p); R = {}
        tn = np.degrees(np.arctan2(x - XC, z + .022)); ctop = .9755 - .0245 * np.clip(1 - np.abs(tn) / 27, 0, 1) ** 1.1
        t, ys, r = s.skull; rad = np.hypot(x - XC, z); i = (180 - np.abs(th)) / 4; j = (y - ys[0]) / (ys[1] - ys[0]); sk = map_coordinates(r, [np.clip(j, 0, len(ys) - 1), i], order=1)
        hd = rad - sk - .0030; R["deep"] = rad - sk; near_ = (z > .02) & (y > 1.02) & (y < 1.09); hd[near_] -= .0016 * (poly_sd(face_uv(p[near_]), deg(EYE)) < .004); hd = np.minimum(hd, (y - 1.004) * 3); up = y - np.interp(np.abs(th), *HAIRLINE.T) + .0005
        ear = (np.abs(th) > 82) & (np.abs(th) < 126) & (y > 1.010) & (y < 1.079) & (rad < .0715) & (rad > .030); hd[(ear & (y < 1.074)) | ((x < 0) & (np.abs(th) > 66) & (y < np.interp(np.abs(th), *HAIRLINE.T) - .004) & (y > 1.0))] = -1
        curl = (sx > .046) & (y > .98) & (y < 1.02) & (rad > .062) & (x > 0); R["hair"] = np.where(curl, 1., np.maximum(ss(-AA, AA, hd), ss(-AA, AA, up) * (y > 1.0))) * (y > .975)
        R["head"] = ss(-AA, AA, y - ctop) * (arm == 0); R["ctop"] = ctop; R["tn"] = tn
        for a in (-1, 1): pass
        u = np.radians(th) * (.1 - .036 * ss(.93, .96, y) ); v = y.copy(); ya = y.copy(); xo = np.zeros(len(p)); psi = np.zeros(len(p))
        for a in (-1, 1):
            k = np.nonzero((np.sign(x - XC) == a) & (sx > .09) & (y > .38) & (y < .94))[0]
            xa, yy = arm_frame(p[k], a); ax = s.axis[a]; psi[k] = np.arctan2(p[k, 2] - np.interp(yy, ax[0], ax[2]), xa - np.interp(yy, ax[0], ax[1])); ya[k] = yy; xo[k] = xa
        q = arm != 0; u[q] = (psi[q] * .032); v[q] = ya[q]; R["psi"], R["ya"] = psi, ya
        leg = (y < .312) & (z < .058); a = np.arctan2((sx - .062), z + .014); u[leg] = a[leg] * .032
        flap = (z > .055) & (y < .598) & (y > .2) & (sx < .0427); u[flap] = x[flap]; R["flap"] = flap
        R["u"], R["v"] = u, v; R["sash"] = ss(-AA, AA, sash_y(p) - y) * ss(-AA, AA, y - .5915) * (arm == 0)
        R["kw"] = np.interp(y, [.60, .75, .82, .87, .90, .925, .945, .958, .97], [.0315, .0315, .0345, .0395, .0445, .0530, .0650, .0800, .1]); return R

    def paint(s, p, nrm, arm, curv, height_only=False):
        n = len(p); x, y, z = p.T; sx = np.abs(x - XC); R = s.regions(p, arm); u, v, ya, psi = R["u"], R["v"], R["ya"], R["psi"]; th = angle(p)
        c = np.tile(RED, (n, 1)); rough = np.full(n, .62); metal = np.zeros(n); H = np.zeros(n); emi = np.zeros(n); front = z > .0
        dots = lattice(u, v, .0036); tone = noise(p, 38, 3); vary = noise(p, 150, 5)
        def put(m, col, rg=None, mt=None):
            nonlocal c, rough, metal
            c = mix(c, col, m)
            if rg is not None: rough = rough + (rg - rough) * m
            if mt is not None: metal = metal + (mt - metal) * m
        def cloth(col, lo, hi, amt):                          # printed halftone: darker dots, lighter thread glints, slow tonal drift
            k = np.tile(col, (n, 1)); k = mix(k, lo, amt * ss(.15, .75, dots) * (.75 + .25 * tone)); k = mix(k, hi, amt * .55 * ss(.3, .9, -dots)); return k * (1 + .035 * tone)[:, None]
        dots = dots * (1 - .65 * ss(.925, .95, y) * (1 - ss(.985, 1., y)) * (arm == 0)); red = cloth(RED, rgb("#B82A1C"), RED_L, .30); blue = cloth(BLUE, BLUE_D, BLUE_L, .42); H += .00004 * dots
        put(np.ones(n), red)
        # arms: pointed-arch web lines, halftone fade to purple, hands
        body = arm == 0; A = np.nonzero((ya < .80) & (arm != 0))[0]
        if len(A):
            P_, Y_, X_ = psi[A], ya[A], x[A]; w = 2 * np.pi / 7; t = np.abs(((P_ + .25) / w) % 1 - .5) * 2; r_ = .031; m = np.zeros(len(A))
            for y0, h, sh in ((.688, .068, 0), (.640, .052, 0), (.604, .045, 0)):
                f = y0 + h * (1 - t ** 1.7); sl = h * 1.7 * np.maximum(t, 1e-3) ** .7 / (w * r_ / 2); m = np.maximum(m, line((Y_ - f) / np.sqrt(1 + sl ** 2), .00075) * (Y_ > y0 - .004))
            m = np.maximum(m, line((1 - t) * w * r_ / 2, .00065) * ss(.772, .745, Y_)); m *= ss(.778, .766, Y_)
            k = np.zeros(n); k[A] = m; put(k * .8, RED_D)
            top = np.where(X_ < 0, .700, .690); bot = np.where(X_ < 0, .625, .580); g_ = np.clip((top - Y_ + .012 * np.cos(P_ + .6)) / (top - bot), 0, 1)
            k[A] = ss(-.16, .16, (g_ * 2.5 - 1.25) + .9 * lattice(P_ * .032, Y_, .0042)); put(k, PURPLE)
            k[A] = line(Y_ - .7715, .0009) * .7; put(k, RED_D)
        for a in (-1, 1):
            k = np.nonzero((arm == a) & (y < .575))[0]
            if not len(k): continue
            q = np.stack([(p[k, 0] - .2 * a) * .2588 * -a + (p[k, 2] - .03) * .9659, p[k, 1] - .49], 1) * 1000; q[:, 0] += 0 if a < 0 else -.5     # dorsal plane, mm; +x = thumb side
            ov = [spline(e, 5) for e in ([(-27, 44, 1.2), (-28.5, 26, 1.3), (-27.5, 14, 1.5), (-22, 5, 1.7), (-13, -2.5, 1.7), (-4, -8, 1.5)], [(-4, -8, 1.5), (3, -2, 1.7), (9.5, 7, 1.6), (11, 16, 1.4), (8.5, 27, 1.2), (3, 38, 1.)],
                  [(-24, 40, 1.), (-22, 28, 1.3), (-18, 21, 1.5), (-10.5, 16.5, 1.5), (-5, 9, 1.4), (-4, 3, .7)], [(-4, 3, .7), (-2.5, 12, 1.4), (2, 20, 1.5), (5, 27, 1.3), (4, 38, 1.)],
                  [(-8, 42, .8), (-7, 30, 1.2), (-5, 21, .7)], [(-4, -8, 1.5), (-3, -13, 1.2), (-7, -19, .8)])]
            dors = nrm[k] @ np.array([.9659 * a, 0, .2588]); d = np.min([seg_dist(q, e) for e in ov], 0); m = fill(d, .35) * ss(-.15, .15, dors)
            fing = [((6, -20), (-5, -75.5)), ((-9, -22), (-24, -78.5)), ((-22, -16), (-38, -74)), ((-36, -6), (-50, -60)), ((13.5, 4), (15.5, -36.5))]
            D, Q = [], []
            for f0, f1 in fing: f0, f1 = np.array(f0, float), np.array(f1, float); e = f1 - f0; L_ = np.linalg.norm(e); t = (q - f0) @ e / L_; D.append(np.linalg.norm(q - f0 - np.clip(t, 0, L_)[:, None] * e / L_, axis=1)); Q.append(L_ - t)
            i = np.argmin(D, 0); rem = np.take_along_axis(np.array(Q), i[None], 0)[0]; sag = .10 * np.minimum(np.take_along_axis(np.array(D), i[None], 0)[0], 6) ** 2 * .5
            on = (np.array([54, 56, 58, 52, 26.])[i] > rem) & (np.min(D, 0) < 9); m = np.maximum(m, on * np.maximum.reduce([fill(rem - 14 + sag, .35), line(rem - 22 + sag, .9, .35), line(rem - 34 + sag, 1.2, .35), line(rem - 38.5 + sag, .6, .35)]))
            f = np.zeros(n); f[k] = m; put(f, mix(np.tile(RED, (n, 1)), RED_L, .5 * ss(0, 1, dots))); H += f * .00012
        # torso panel, collar
        fb = (y > .60) & body
        kurta = fill(sx - R["kw"]) * (y > .60) * (arm == 0) * (1 - R["head"]); near = (y > .80) & (sx > .1); kurta *= ~near
        put(kurta, blue, .7); put(line(sx - R["kw"] - .0006, .0007) * (y > .6) * (y < .952) * (arm == 0) * ~near * (1 - R["head"]) * .8, BLUE_D)
        cr = y - R["ctop"]; put(line(cr + .0022, .0010) * (1 - R["head"]) * (y > .94), BLUE_L); H += .0004 * ss(.0012, -.0006, cr) * ss(.915, .955, y) * (arm == 0)
        # shoulder medallions
        for a in (-1, 1):
            e0 = np.array([.90 * a, .27, .34]); e0 /= np.linalg.norm(e0); k = np.nonzero((np.sign(x - XC) == a) & (y > .80) & (sx > .10))[0]
            if not len(k): continue
            c0 = np.array([a * .1555 - (.004 if a > 0 else .008), .8640, .012]); up = np.array([0, 1, 0.]) - e0[1] * e0; up /= np.linalg.norm(up); ri = np.cross(up, e0); q = p[k] - c0; U_, V_ = q @ ri, q @ up
            rr = np.hypot(U_, V_); rr = rr * (1 + 3. * rr ** 2 / .036 ** 2 * .02); an = np.arctan2(U_, V_); S = .0400; seg = (an / (2 * np.pi / 8)) % 1; tt = np.abs(seg - .5) * 2; e = np.maximum((.5 - np.abs(seg - .5)), 0) * 2 * np.pi / 8 * rr
            bul = 1 - tt ** 2; lo, hi = S * (.74 - .085 * bul), S * (.93 + .075 * bul); gap = .0013
            m = fill(np.maximum.reduce([rr - hi, lo - rr, gap - e]))                                  # outer ring of eight cells
            m = np.maximum(m, fill(np.maximum.reduce([rr - S * (.665 - .085 * bul), S * (.53 - .085 * bul) - rr, gap * .9 - e])))   # web crescents
            t = np.linspace(0, 2 * np.pi, 48, endpoint=False); drop = lambda s_: np.stack([.0098 * s_ * np.sin(t) * np.sin(t / 2) ** .8 * 1.05, .0150 * s_ * np.cos(t) - .0012], 1); Q = np.stack([U_, V_], 1)
            d1 = poly_sd(Q, drop(1)); m = np.where(d1 < .0012, 0, m); m = np.maximum(m, line(d1 + .0012, .0013)); m = np.maximum(m, fill(poly_sd(Q, drop(.52)) ))
            eye_ = np.minimum(seg_dist(Q, [(-.0019, -.0048, .0005), (0, -.0018, .0005), (.0019, -.0048, .0005)]), np.linalg.norm(Q - [0, .0012], axis=1) - .0007); m *= 1 - fill(eye_)
            f = np.zeros(n); f[k] = m * (nrm[k] @ e0 > .15) * (q @ e0 > -.022); put(f, cloth(rgb("#4C92E4"), BLUE_D, BLUE_L, .35), .6); H += f * .00015
        # chest spider (and the matching back one)
        k = np.nonzero((y > .640) & (y < .93) & (sx < .092) & (arm == 0))[0]
        if len(k):
            q = np.stack([sx[k], y[k]], 1); d, cut = emblem_sd(q); q2 = np.maximum(d, -cut); f = np.zeros(n); lim = np.abs(nrm[k, 2]) > .12; f[k] = fill(q2 - .0011, .0006) * lim * .35; put(f, NAVY_D)
            f = np.zeros(n); f[k] = fill(q2) * lim; put(f, mix(np.tile(CREAM, (n, 1)), CREAM_D, .30 * ss(-.2, 1, tone + .4 * dots)), .5); H += .00022 * f
        # legs: blue tights, red outer panel with teal and red piping
        hd = hem_dist(p) + 1. * (np.hypot(x - XC, z) < np.interp(th, *s.hemr) - .0105)
        hy = np.where(th > 0, np.interp(np.abs(th), *np.array(HEM[1]).T), np.interp(np.abs(th), *np.array(HEM[-1]).T)); low_ = (y > hy - .013) & (y < hy) & (np.abs(th) > 30) & (np.hypot(x - XC, z) > np.interp(th, *s.hemr) - .008); hd[low_] = np.minimum(hd[low_], .0048)
        yin = np.where(z > 0, np.interp(sx, [.03, .043, .055, .065, .077, .1], [.291, .2935, .299, .310, .328, .345]), np.interp(sx, [.03, .043, .055, .065, .077, .1], [.296, .300, .312, .322, .330, .345]))
        hy = np.where(th > 0, np.interp(np.abs(th), *np.array(HEM[1]).T), np.interp(np.abs(th), *np.array(HEM[-1]).T)); hy = np.where((np.abs(th) < 31) | (np.abs(th) > 164), .6, hy)
        dh = (y < .592) & body & ~R["flap"] & ((y > np.minimum(yin, hy)) & ((y > hy) | (y > yin)) | (hd < .0088)); lg = (y < .345) & ~dh & ~R["flap"] & (arm == 0); L_ = lg * 1.; put(L_, blue, .68)
        a = np.abs(np.arctan2(sx - .062, z + .014)); e = np.where(sx - .062 > -.01, (a - np.pi / 2), 9); fr = (z + .014) - .0135; bk = -(z + .014) - .027; bt = .165 - y
        d = np.maximum.reduce([fr, bk, bt, .062 - sx]); k_ = L_ * (sx > .062); put(k_ * fill(d), BLUE_L); put(k_ * fill(d + .0016), RED); put(k_ * fill(d + .0036), BLUE_L); put(k_ * fill(d + .0046), TEAL); put(k_ * fill(d + .0088), red)
        put(k_ * line(d + .0088, .0005) * .6, RED_D); H += .0002 * k_ * fill(d, .0008)
        # dhoti: royal navy, brushed folds, gold/teal piping
        st = ss(.25, 1.0, noise(p * [1, .12, 1], 420, 9)) * ss(-.3, .8, noise(p, 30, 11)); navy = cloth(NAVY, NAVY_D, NAVY_L, .34); navy = mix(navy, NAVY_L, .22 * st); under = dh & (y < hy) & (hd > .0088) & ~((np.abs(th) > 164) & (y > .468))
        navy = mix(navy, NAVY_D, .55 * under); put(dh * 1., navy, .72)
        tr = dh & (np.abs(th) > 29) & (np.abs(th) < 168); s_ = np.radians(th) * .1 + 0; al = th * .0017 + y * .7
        put(tr * fill(hd - .0088), NAVY_D); put(tr * fill(hd - .0080), TEAL, .55); put(tr * fill(hd - .0052) , mix(np.tile(rgb("#E8902A"), (n, 1)), rgb("#FFC765"), ss(.1, .7, lattice(th * .0017, y, .0044))), .42, .35)
        put(tr * line(hd - .0053, .0005), rgb("#8A3A12")); 
        rim = under & (hd > .011) & (y < yin + .02) & (y > yin); put(rim * fill((y - yin) * .8 - .0050), rgb("#E8902A"), .42, .35); put(rim * line((y - yin) * .8 - .0050, .0005), rgb("#8A3A12"))
        # sash and hanging flap: lighter blue with brush streaks following the cloth
        sh = R["sash"]; fl = (R["flap"] & body) * 1.
        s1 = noise(p * [.10, 1, .10] + [0, .02 * 0, 0], 620, 21); s2 = noise(p * [1, .07, 1], 640, 22); pat = ss(-.3, .7, noise(p, 26, 23)); k_ = np.maximum(sh, fl)
        sb = cloth(rgb("#4486CF"), BLUE_D, BLUE_L, .45); q = np.where(fl > 0, s2, s1); sb = mix(sb, rgb("#8CC0E2"), .62 * ss(.35, .95, q) * pat); sb = mix(sb, BLUE_D, .40 * ss(.35, 1.0, -q) * pat); put(k_, sb, .7)
        put(fl * line(sx - .0405, .0010) * .7, BLUE_L); put(fl * line(y - .2645, .0010) * .7, BLUE_L); put(line(sash_y(p) - y - .0018, .0009) * sh * .7, BLUE_L)
        # feet: blue sock-sandal with purple web straps, brown toes, heel and sole
        ft = (y < .070) & body; a_, zf = foot(p); toe, lobe, tb = toes(p); q = np.stack([a_, zf], 1) * 1000
        d = np.min([seg_dist(q, spline(e, 5)) for e in ([(0, 91, 2.2), (-3, 78, 2.8), (-13, 62, 3.), (-27, 45, 3.), (-41, 26, 3.2)], [(0, 91, 2.2), (4, 76, 2.8), (11, 60, 3.), (20, 40, 3.2)],
             [(-20, 56, 1.4), (-9, 55, 1.2), (1, 60, 1.2), (12, 58, 1.4)], [(-31, 41, 1.4), (-14, 40, 1.2), (3, 44, 1.2), (18, 44, 1.4)], [(-4, 74, 1.), (-5, 58, 1.2), (-6, 42, 1.2), (-8, 26, 1.2)])], 0)
        web = fill(d, .35) * (nrm[:, 1] > .1); heel = fill(-(zf + .020) * -1 + 0 * y) * 0; put(web * ft, PURPLE, .5); H += .0004 * web * ft
        hs = fill(zf + .026 + .25 * (y - .02)); put(hs * ft * .95, BROWN); put(line(zf + .026 + .25 * (y - .02), .0022) * ft, PURPLE)
        put(line(y - .0215 - .10 * np.maximum(zf - .02, 0) * 0, .0024) * ft * (zf < .062) * (zf > -.026), PURPLE)
        br = mix(np.tile(BROWN, (n, 1)), rgb("#3E1B0C"), ss(.60, .97, lobe)); br = mix(br, rgb("#B26C3A"), .7 * ss(.55, 0, lobe)); tip = .1185 - 22 * (a_ + .010) ** 2; nl = np.hypot(lobe * np.where(a_ > .0015, .0085, .0046) / np.where(a_ > .0015, .0045, .0026), (zf - tip + .0065) / np.where(a_ > .0015, .0050, .0034)) - 1; br = mix(br, rgb("#D9A27A"), fill(nl * .003) * (nrm[:, 1] > .2) * .9); put(toe * ft, br, .55); H -= .0012 * toe * ft * ss(.45, 1, lobe) ** 2
        nail = np.zeros(n); put(line(tb, .0011) * ft * (y > .008), PURPLE); sole = fill(y - .0085); put(sole * ft * (1 - toe * .0), rgb("#6E3819"), .75); put(line(y - .0085, .0007) * ft, rgb("#3A1A0C"))
        # jewellery
        yt = ya - .45 * z; rb = (arm == -1) & (y < .70); lb = (arm == 1) & (y < .70); hb = p[:, 1]
        cuffR = rb * ss(.5905 - .0010, .5905 + .0010, yt + 9) ; gold = np.zeros(n); bnd = np.zeros(n); bF = np.stack([np.ones(n), np.cos(psi), np.sin(psi), np.cos(2 * psi), np.sin(2 * psi)], 1)
        for a in (-1, 1): bnd = np.maximum(bnd, (arm == a) * win(0, 1, (ya - bF @ s.band[a][0] + .0010) / np.maximum(bF @ (s.band[a][1] - s.band[a][0]) + .0024, .01), .012))
        bz = np.where(arm == -1, y + .10 * (x + .21), y - .10 * (x - .21))
        gold = np.maximum(gold, bnd); gold = np.maximum(gold, rb * win(s.cuff[-1], .6335, yt, AA)); gold = np.maximum(gold, lb * win(s.cuff[1], .5595, yt, AA))
        gold = np.maximum(gold, body * win(.0632, .1290, y, AA)); gd = np.tile(GOLD, (n, 1)); gd = mix(gd, rgb("#D07F1E"), .55 * ss(.1, .75, lattice(u, v, .0030))); gd = mix(gd, GOLD_L, .75 * ss(.05, .22, curv)); gd = mix(gd, GOLD_D, .85 * ss(-.05, -.20, curv))
        put(gold, gd, .37 + .05 * vary, .80)
        # painted red scribbles of the reference on the smooth parts of the cuffs
        f = np.zeros(n); k = np.nonzero(gold * (arm == 0) > .5)[0]
        if len(k):
            t = np.arctan2(sx[k] - .062, z[k] + .014); w_ = .1035 + .0065 * np.sin(2 * t + .4); w2 = .0790 + .0055 * np.sin(2 * t + 2.2); f[k] = np.maximum.reduce([line(y[k] - w_, .0009), line(y[k] - w2, .0009), line(y[k] - .1215, .0009), line(y[k] - .0725, .0009)])
        k = np.nonzero(gold * rb > .5)[0]
        if len(k):
            t = psi[k]; q = yt[k]; f[k] = np.maximum.reduce([f[k], line(q - .6255 + .0015 * np.sin(3 * t), .0010), line(q - .6135 + .0015 * np.sin(2 * t), .0009), line(q - .5655 + .002 * np.sin(2 * t), .0010), line(q - .5520 + .002 * np.sin(3 * t + 1), .0010)])
        k = np.nonzero(gold * lb > .5)[0]
        if len(k): t = psi[k]; q = yt[k]; f[k] = np.maximum(f[k], np.maximum(line(q - .5370 + .0018 * np.sin(2 * t), .0010), line(q - s.cuff[1] - .012 + .0018 * np.sin(3 * t), .0009)))
        put(f, rgb("#A32A12"), .45, .3)
        # mask
        hdm = np.nonzero(R["head"] > 0)[0]
        if len(hdm):
            q = face_uv(p[hdm]); a = np.degrees(q[:, 0] / .066); yy = y[hdm]; fr = z[hdm] > -.004; low = ss(1.012, .988, yy); tn = np.abs(R["tn"][hdm]); C = c[hdm].copy(); rg = rough[hdm].copy(); hh = np.zeros(len(hdm)); G = lambda m, col: C.__setitem__(slice(None), mix(C, col, m))
            pu = np.maximum(fill(poly_sd(q, deg(LOWER))) * fr, fill((tn - 50) * .0006) * (yy < .996) * (z[hdm] > -.02) * (np.hypot(x[hdm] - XC, z[hdm] + .022) < .043))
            pc = mix(np.tile(PURPLE, (len(q), 1)), PURPLE_D, .45 * ss(1.02, .97, yy)); pc = mix(pc, rgb("#7A2F7E"), .30 * ss(.2, .8, dots[hdm])); G(pu, pc)
            uu = q[:, 0] + (np.radians(tn) * .052 - q[:, 0]) * low; dx, dy = uu, 1.0305 - yy; rr = np.hypot(dx, dy); ph = np.degrees(np.arctan2(dx, dy)); rays = np.array([0, 17, 36, 56, 76, 100.])
            i = np.clip(np.searchsorted(rays, ph) - 1, 0, 4); t = np.clip((ph - rays[i]) / (rays[i + 1] - rays[i]), 0, 1); w = np.minimum(np.abs(ph - rays[i]), np.abs(rays[i + 1] - ph)) * np.pi / 180 * rr; m = line(w, .00055)
            for r_ in (.011, .020, .030, .0415, .054, .067, .080, .094): m = np.maximum(m, line(rr - r_ * (1 - .13 * (1 - (2 * t - 1) ** 2)), .0005))
            G(m * pu * (rr > .004), rgb("#E04A2C")); hh -= .00008 * m * pu
            G(line(poly_sd(q, deg(LOWER)), .0006) * fr * (yy > 1.0) * (a < 71), RED_L)
            ey = poly_sd(q, deg(EYE)); sd = seg_dist(q, deg(BROW)); bd = poly_sd(q, np.concatenate([deg(BROW)[2:, :2], deg(EYE)[9:10], deg(EYE)[:9][::-1]])); up_ = (yy > np.interp(a, *deg(EYE)[:10][::-1].T[:2] if False else (EYE[:10][::-1, 0], EYE[:10][::-1, 1])))
            G(fill(bd) * fr * (a < 60), rgb("#4A1D66")); G(fill(ey - .0052) * fr, np.where((yy > 1.046 + .00055 * (a - 38))[:, None], rgb("#3F6FD6"), rgb("#3C86B4"))); G(line(ey - .0052, .0006) * fr, rgb("#241046"))
            wall = np.maximum(ss(.50, .62, nrm[hdm, 0] * np.sign(x[hdm] - XC)), ss(-.0008, -.0018, R["deep"][hdm])) * (a < 24) * (yy < 1.058) * (ey < .0050); G(np.maximum(fill(ey - .0004), wall) * fr, rgb("#1C0F20")); G(line(ey - .0002, .0005) * fr, rgb("#0C0610"))
            wm = fill(poly_sd(q, deg(WHITE))) * fr; G(wm, rgb("#FDFDFB")); rg = rg + (.34 - rg) * fill(ey) * fr; emi[hdm] = wm
            sw = np.maximum(fill(sd), fill(seg_dist(q, deg(SWOOSH)))) * fr; G(sw, CREAM); G(fill(seg_dist(q, deg(SWOOSH)[:3]) + .0004) * 0, CREAM_D); rg = rg + (.45 - rg) * sw
            di = np.abs(q[:, 0]) / .0043 + np.abs(yy - 1.0665) / .0078 - 1; di *= .0036; G(fill(di - .0009) * fr, RED_D); G(fill(di) * fr, CREAM); G(line(di + .0017, .0004) * fr, rgb("#C98B2A")); G(fill(di + .0027) * fr, rgb("#2B1740"))
            hr = R["hair"][hdm]; hs_ = ss(.03, .17, curv[hdm]) * .55 + .35 * ss(.3, .95, noise(p[hdm] * [1, .35, 1], 260, 31)) * ss(-.02, .10, curv[hdm]); hc = mix(np.tile(HAIR, (len(q), 1)), HAIR_P, np.clip(hs_, 0, 1) * .75)
            C = mix(C, hc, hr); rg = rg + (.60 + .08 * vary[hdm] - rg) * hr; emi[hdm] *= 1 - hr; hh = hh * (1 - hr) + hr * .00006 * noise(p[hdm] * [1, .3, 1], 900, 33)
            m = R["head"][hdm]; c[hdm] = mix(c[hdm], C, m); rough[hdm] += (rg - rough[hdm]) * m; H[hdm] += (hh - H[hdm]) * m; metal[hdm] *= 1 - m; emi[hdm] *= m
        return np.clip(c, 0, 1), np.clip(rough, .05, 1), np.clip(metal, 0, 1), H, emi


def maps(g):
    fn = np.cross(g.U[g.weld[g.F[:, 1]]] - g.U[g.weld[g.F[:, 0]]], g.U[g.weld[g.F[:, 2]]] - g.U[g.weld[g.F[:, 0]]]).astype(float); fu, W, nv = unit(fn), g.weld[g.F], unit(vnormal(g.U.astype(float), g.weld[g.F]))
    for _ in range(4):                                       # vertex normals follow the dominant surface, not stray slivers
        q = np.zeros_like(nv); [np.add.at(q, W[:, i], fn * np.maximum((fu * nv[W[:, i]]).sum(1), .02)[:, None] ** 2) for i in range(3)]; nv = unit(q)
    g.N = nv[g.weld].astype(np.float32); g.tangents()
    pt = Painter(g); pt.cuff = {-1: .513, 1: .5135}; W = g.weld[g.F]; CN = corner_normals(pt.U, W, pt.soft)
    from scipy.ndimage import distance_transform_edt
    def owners(S):
        """Texel -> triangle index, grown by a 3 px margin so painted edges cross UV seams cleanly; plus the fill map for the rest."""
        fid = np.full((S, S), -1, np.int32); uv = g.UV.astype(float)[g.F] * S - .5; lo, hi = np.maximum(np.floor(uv.min(1)).astype(int), 0), np.minimum(np.ceil(uv.max(1)).astype(int), S - 1)
        for i, (a, b, c) in enumerate(uv):
            x0, y0 = lo[i]; x1, y1 = hi[i]; d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(d) < 1e-12: continue
            X, Y = np.arange(x0, x1 + 1)[None] - a[0], np.arange(y0, y1 + 1)[:, None] - a[1]; v = (X * (c[1] - a[1]) - (c[0] - a[0]) * Y) / d; w = ((b[0] - a[0]) * Y - X * (b[1] - a[1])) / d
            m = (v >= -1e-4) & (w >= -1e-4) & (v + w <= 1 + 1e-4); fid[y0:y1 + 1, x0:x1 + 1][m] = i
        ds, ix = distance_transform_edt(fid < 0, return_indices=True); k = ds < 3.2; fid[k] = fid[ix[0][k], ix[1][k]]
        return fid, k
    def samples(fid, k, m=500_000):
        """Chunks of surface samples: linear texel index, face, barycentrics, position (extrapolated in the margin), shading normal, arm id, curvature."""
        S = len(fid); L = np.flatnonzero(k)
        for l in np.array_split(L, len(L) // m + 1):
            f = fid.ravel()[l]; yy, xx = np.divmod(l, S); a, b, c = (g.UV[g.F[f, i]].astype(float) * S - .5 for i in range(3)); d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
            v = ((xx - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (yy - a[:, 1])) / d; w = ((b[:, 0] - a[:, 0]) * (yy - a[:, 1]) - (xx - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
            B = np.stack([1 - v - w, v, w], 1); T3 = pt.U[W[f]]; p = (T3 * B[:, :, None]).sum(1); B = B.clip(0, 1); B /= B.sum(1, keepdims=True); p0 = (T3 * B[:, :, None]).sum(1); far = np.linalg.norm(p - p0, axis=1) > .003; p[far] = p0[far]
            yield l, f, B, p, unit((CN[f] * B[:, :, None]).sum(1)), pt.arm[W[f]][np.arange(len(f)), B.argmax(1)], (pt.curv[W[f]] * B).sum(1)
    def finish(o, k): i = distance_transform_edt(~k, return_distances=False, return_indices=True); return o[i[0], i[1]]
    q8 = lambda v: np.rint(np.clip(v, 0, 1) * 255).astype(np.uint8)
    S = 4096; fid, k = owners(S); alb = np.zeros((S * S, 3), np.uint8)
    for l, f, B, p, sm, arm, cv in samples(fid, k): alb[l] = q8(pt.paint(p, sm, arm, cv)[0])
    alb = finish(alb.reshape(S, S, 3), k); S = 2048; fid, k = owners(S); orm, nrm = np.zeros((S * S, 3), np.uint8), np.full((S * S, 3), 128, np.uint8); emi = np.zeros(S * S, np.uint8)
    for l, f, B, p, sm, arm, cv in samples(fid, k):
        N, T = unit((g.N[g.F[f]] * B[:, :, None]).sum(1)), (g.T[g.F[f], :3] * B[:, :, None]).sum(1); T = unit(T - N * (T * N).sum(1, keepdims=True)); Bt = np.cross(N, T) * g.T[g.F[f][:, 0], 3][:, None]
        e = .00035; ev = lambda d: pt.paint(p + d * e, sm, arm, cv)[1:]; ro, me, _, em = ev(0 * T); gT, gB = ((ev(d)[2] - ev(-d)[2]) / (2 * e) for d in (T, Bt)); n = unit(sm - T * gT[:, None] - Bt * gB[:, None])
        ts = unit(np.stack([(n * T).sum(1), (n * Bt).sum(1), np.maximum((n * N).sum(1), .05)], 1)); ao = np.clip((pt.ao[W[f]] * B).sum(1) * 1.08, .25, 1); orm[l], nrm[l], emi[l] = q8(np.stack([ao, ro, me], 1)), q8(ts * .5 + .5), q8(em * .16)
    return alb, finish(orm.reshape(S, S, 3), k), finish(nrm.reshape(S, S, 3), k), finish(emi.reshape(S, S), k)


def main():
    a = [q for q in sys.argv[1:] if q[:2] != "--"]
    if a: src = a[0]
    else: src = tempfile.mktemp(suffix=".glb"); Path(src).write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show", "bb14404:models/indian_spiderman.glb"]))
    out = a[1] if len(a) > 1 else str(ROOT / "models/indian_spiderman.glb")
    g = GLB(src); remesh_patches(g); P = geometry(g); g.set_positions(P); g.U = P
    if "--geo" not in sys.argv: reatlas(g)
    if "--geo" not in sys.argv:
        import io; from PIL import Image
        alb, orm, nrm, emi = maps(g); g.set_image("orm", orm); g.set_image("normal", nrm)
        g.set_image("emissive", np.repeat(emi[::2, ::2, None], 3, 2))
        f = io.BytesIO(); Image.fromarray(alb).save(f, "JPEG", quality=93, subsampling=0); im = g.j["images"][g.slot["albedo"]]; im["mimeType"] = "image/jpeg"; g.views[im["bufferView"]] = bytearray(f.getvalue())
    g.save(out)


if __name__ == "__main__": main()
