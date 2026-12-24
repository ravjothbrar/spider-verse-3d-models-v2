#!/usr/bin/env python3
"""Second pass for iron_spider: cut out the lumpy back-arm knuckles, blade roots and sockets, and fuse in clean machined parts.
Run after refine.py:  python3 pipeline/chars/iron_spider/hinges.py [in.glb] [out.glb]      (needs: pip install manifold3d)
Everything outside the cuts keeps its geometry, UVs, normals and tangents; new faces use two flat swatches in a free atlas corner."""
import struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, manifold3d as mf
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull
sys.path.insert(0, str(Path(__file__).resolve().parent)); import refine as R
from glbio import GLB, unit
M = mf.Manifold
# per joint (from the blade): cut distance towards the tip / towards the body, metres along the arm
CUT = {0: (.060, .036), 1: (.034, .036), 2: (.036, .036)}

def basis(t, h=None):
    h = np.array([.3, .8, .5]) if h is None else h; u = unit(h - t * (h @ t)); return u, np.cross(t, u)
def hull(*p): return M.hull_points(np.vstack(p).astype(np.float32))
def disc(c, t, r, n=22):
    u, v = basis(t); a = np.arange(n) * 2 * np.pi / n; return c + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
def drum(c, t, r, w, ch=.0010, n=22):
    """Points of a chamfered cylinder centred on c, axis t, radius r, full width w."""
    return np.vstack([disc(c + t * z, t, q, n) for z, q in ((-w / 2, r - ch), (-w / 2 + ch, r), (w / 2 - ch, r), (w / 2, r - ch))])

class Arms:
    def __init__(s, base):
        s.s = R.Suit(base); s.s.geometry(); s.s.charts(); s.s.recess()
    def section(s, k, m0, h=.0045):
        """Convex outline of arm k at arc length m0: centre, axis (towards the body), ring of plane points."""
        S = s.s; q = (S.mi == k) & (S.md < .012); P = S.U[q]; mu = S.mu_s[q]; mid = lambda a: P[np.abs(mu - a) < h].mean(0)
        t = unit(mid(m0 + .010) - mid(m0 - .010)); c = mid(m0); X = P[(np.abs((P - c) @ t) < h) & (np.linalg.norm(P - c, axis=1) < .035)]
        u, v = basis(t); Q = np.c_[(X - c) @ u, (X - c) @ v]; Q = Q[ConvexHull(Q).vertices]; o = Q.mean(0); c = c + o[0] * u + o[1] * v; Q = Q - o
        a = np.arctan2(Q[:, 1], Q[:, 0]); g = np.arange(16) * 2 * np.pi / 16; i = np.argsort(a); r = np.interp(g, a[i], np.linalg.norm(Q[i], axis=1), period=2 * np.pi)
        r = np.convolve(np.r_[r[-2:], r, r[:2]], [.1, .2, .4, .2, .1], "valid"); return c, t, np.cos(g)[:, None] * u + np.sin(g)[:, None] * v, r
    @staticmethod
    def ring(sec, z=0., k=1., add=0.): c, t, d, r = sec; return c + t * z + d * (r * k + add)[:, None]
    def parts(s, mesh):
        cut, new, dark = [], [], []; ring = s.ring
        for k, a in enumerate(R.MECH):
            for n in range(3):
                j = R.JOINT[a][n]; lo, hi = CUT[n]; A, B = s.section(k, j - lo), s.section(k, j + hi); ra, rb = A[3].mean(), B[3].mean()
                x = np.linalg.lstsq(np.c_[A[1], B[1]], B[0] - A[0], rcond=None)[0]; bend = np.degrees(np.arccos(np.clip(A[1] @ B[1], -1, 1)))     # corner where both shaft axes meet
                c = ((A[0] + A[1] * x[0]) + (B[0] - B[1] * x[1])) / 2 if bend > 25 else (A[0] + B[0]) / 2
                L = np.linalg.norm(B[0] - A[0]); mid = (A[0] + B[0]) / 2
                if np.linalg.norm(c - mid) > .45 * L: c = mid + unit(c - mid) * .45 * L
                h = np.cross(A[1], B[1]) if bend > 12 else s.h; h = unit(h); s.h = h; r = np.clip(1.22 * rb, .0125, .0165); w = 2.05 * min(rb, .0125)
                print(a, n, "bend %.0f" % bend, "c", c.round(3), "ra %.4f rb %.4f r %.4f L %.3f" % (ra, rb, r, L))
                S = s.s; q = (S.mi == k) & (np.abs(S.mu_s - j) < max(lo, hi)) & (S.md < 0); far = np.linalg.norm(S.U[q] - c, axis=1); rr = far.max() + .002
                ball = S.U[q]; ball = ball[((ball - A[0]) @ A[1] > .001) & ((ball - B[0]) @ B[1] < -.001)]; ball = c + (ball - c) * 1.12
                ball = ball[((ball - A[0]) @ A[1] > .0005) & ((ball - B[0]) @ B[1] < -.0005)]
                cut.append(hull(ring(A, 0, 1.25, .002), ring(B, 0, 1.25, .002), ball))
                t0 = unit(A[0] - c); t1 = unit(B[0] - c); g = .0010; wt = w * .44; wc = (w - wt) / 2 - g
                tongue = hull(ring(A, -.0015, .99), ring(A, .003, .99), drum(c, h, r * .93, wt))
                cheeks = [hull(ring(B, .0015, .99), ring(B, -.003, .99), drum(c + e * h * (wt / 2 + g + wc / 2), h, r, wc)) for e in (-1, 1)]
                room = hull(drum(c, h, r * 1.02, wt + 2 * g, 0.0001), drum(c + t0 * .05, h, r * 1.02, wt + 2 * g, .0001))      # fork opening the tongue swings in
                new.append(cheeks[0] + cheeks[1] - room); new.append(tongue)
                pin = hull(drum(c, h, r * .60, w + .0024, .0007, 18)); eye = hull(drum(c + h * (w / 2 + .0012), h, r * .36, .0022, .0004, 14)) + hull(drum(c - h * (w / 2 + .0012), h, r * .36, .0022, .0004, 14))
                new.append(pin - eye); dark += [hull(drum(c + e * h * (w / 2 - .0004), h, r * .36, .0014, .0002, 14)) for e in (-1, 1)]
                for X, e in ((A, 1), (B, -1)):                                                 # crisp raised collar over each cut
                    new.append(hull(ring(X, -.0032, 1.0, .0002), ring(X, -.0022, 1.0, .0013), ring(X, .0022, 1.0, .0013), ring(X, .0032, 1.0, .0002)))
        for (c, T, r), (k, a) in zip(s.s.roots, enumerate(R.MECH)):                            # sockets: stepped round flange, then a cone down to the strut
            top = R.JOINT[a][3] - .052; B = s.section(k, top); f = r + .0065; z = lambda q: c + T * q; H = np.linalg.norm(B[0] - c); d = unit(B[0] - c)
            new += [hull(disc(z(-.020), T, f), disc(z(.0050), T, f), disc(z(.0062), T, f - .0012)), hull(disc(z(0), T, r + .0028), disc(z(.0095), T, r + .0028), disc(z(.0105), T, r + .0018)),
                    hull(disc(z(.004), T, r + .0004), disc(z(.013), T, r + .0004), ring(B, -.003, 1.0, .0004), ring(B, 0, 1.0, .0004)),
                    hull(ring(B, -.0032, 1.0, .0002), ring(B, -.0022, 1.0, .0013), ring(B, .0022, 1.0, .0013), ring(B, .0032, 1.0, .0002))]
            print("socket", a, "r %.4f flange %.4f to strut %.3f" % (r, f, H))
        return cut, new, dark

def toe(P, c=np.array([-.243, 0, -.099]), d=unit(np.array([-.86, 0, .5])), t0=.034, cap=.050, N=32, K=14):
    """Rounded cap for the rear foot: a loft that starts as the exact instep section at t0 and ends in a half-ellipse toe resting on the ground."""
    e = np.cross([0, 1, 0], d); Q = P[(np.linalg.norm((P - c) * [1, 0, 1], axis=1) < .13) & (P[:, 1] < .10)] - c; X, lat, y = Q @ d, Q @ e, Q[:, 1]
    def section(x): q = np.abs(X - x) < .0035; S = np.c_[lat[q], y[q]]; return S[ConvexHull(S).vertices]
    S = section(t0); B0, T0 = section(t0 - .012), S; slope = (T0[:, 1].max() - B0[:, 1].max()) / .012; down = (T0[:, 1].min() - B0[:, 1].min()) / .012
    g, h = S[:, 1].min(), np.ptp(S[:, 1]); m, w = (S[:, 0].max() + S[:, 0].min()) / 2, np.ptp(S[:, 0]) / 2; dm = (m - (B0[:, 0].max() + B0[:, 0].min()) / 2) / .012; print("toe section: half width %.4f height %.4f slope %.2f sole %.4f slope %.2f drift %.2f" % (w, h, slope, g, down, dm))
    a = np.linspace(0, 2 * np.pi, N, endpoint=False); Z = np.c_[(S[:, 0] - m) / w, (S[:, 1] - g) / h * 2 - 1]; Z = Z[np.argsort(np.arctan2(Z[:, 1], Z[:, 0]))]; fine = np.vstack([np.linspace(p, q, 40, endpoint=False) for p, q in zip(Z, np.roll(Z, -1, 0))])
    ang = np.arctan2(fine[:, 1], fine[:, 0]) % (2 * np.pi); i = np.argsort(ang); R0 = np.interp(a, ang[i], np.linalg.norm(fine[i], axis=1), period=2 * np.pi); se = (np.abs(np.cos(a)) ** 2.5 + np.abs(np.sin(a)) ** 2.5) ** (-1 / 2.5)
    lo, hi = min(g, 0.), .0225; V = []; line = []
    for n, x in enumerate(np.r_[-.03, np.sin(np.linspace(0, np.pi / 2, K)) * .999]):
        u = max(x, 0); k = u * u * (3 - 2 * u); f = np.sqrt(max(1 - u ** 2.8, 0)); base = max(lo, g + down * cap * u * (1 - u)) * (1 - k) + lo * k; top = (g + h + slope * cap * u * (1 - u)) * (1 - k) + hi * k; mid = (top * .45 + base * .55); top, bot = mid + (top - mid) * f, mid - (mid - base) * (.55 + .45 * f)
        r = R0 * (1 - k) + se * k; L = m + dm * cap * u * (1 - u) + w * (1 + .06 * np.sin(np.pi * u)) * f * r * np.cos(a); Y = bot + (top - bot) * (r * np.sin(a) + 1) / 2
        line.append((t0 + cap * x, bot + .0045)); V.append(c + d * (t0 + cap * x) + e * L[:, None] + np.array([0, 1, 0]) * Y[:, None])
    V = np.array(V); rows = len(V); F = [[(i, j), (i, (j + 1) % N), (i + 1, (j + 1) % N), (i + 1, j)] for i in range(rows - 1) for j in range(N)]; idx = lambda q: q[0] * N + q[1]
    T = [[idx(q[0]), idx(q[1]), idx(q[2])] for q in F] + [[idx(q[0]), idx(q[2]), idx(q[3])] for q in F]; pts = np.vstack([V.reshape(-1, 3), V[0].mean(0), V[-1].mean(0)]); n = rows * N
    T += [[n, (j + 1) % N, j] for j in range(N)] + [[n + 1, (rows - 1) * N + j, (rows - 1) * N + (j + 1) % N] for j in range(N)]; T = np.array(T); vol = np.einsum("ij,ij->", pts[T[:, 0]], np.cross(pts[T[:, 1]], pts[T[:, 2]])); T = T if vol > 0 else T[:, ::-1]
    body = M(mf.Mesh(pts.astype(np.float32), T.astype(np.uint32))); assert body.status() == mf.Error.NoError, body.status(); at = lambda x, l, y: c + d * x + e * l + np.array([0, y, 0])
    box = M.hull_points(np.array([at(x, l, y) for x in (t0, .16) for l in (-.07, .07) for y in (-.02, .11)], np.float32)); line = np.array(line); line[-1, 0] += .02; line[0, 0] -= .02
    poly = np.vstack([line, [line[-1, 0], -.05], [line[0, 0], -.05]])                          # side profile of the sole, swept across the foot
    prism = mf.CrossSection([poly[::-1]]).extrude(.2); prism = prism if prism.volume() > 0 else mf.CrossSection([poly]).extrude(.2); o = c - e * .1; s = 1 if np.cross(d, [0, 1, 0]) @ e > 0 else -1
    prism = prism.transform(np.c_[d, [0, 1, 0], e * s, c - e * s * .1]); ring = np.c_[m + (S[:, 0] - m) * 1.02, g + h / 2 + (S[:, 1] - g - h / 2) * 1.02]; seam = M.hull_points(np.array([at(t0 + z, *v) for v in ring for z in (-.0006, .0006)], np.float32))
    return box, body - prism, body ^ prism, seam

def creased(P, F, deg=32):
    """Split-normal vertices: per-corner normals averaged over neighbours within the crease angle."""
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); u = unit(fn); _, W = np.unique(P, axis=0, return_inverse=True); W = W.reshape(-1)[F]; cos = np.cos(np.radians(deg)); N = np.zeros((len(F), 3, 3)); at = {}
    for f, w in enumerate(W):
        for v in w: at.setdefault(v, []).append(f)
    for f, w in enumerate(W):
        for c, v in enumerate(w): q = np.array(at[v]); q = q[u[q] @ u[f] > cos]; N[f, c] = fn[q].sum(0)
    return unit(N)

def main():
    a = sys.argv[1:]; src = a[0] if a else R.ROOT / "models/iron_spider.glb"; out = a[1] if len(a) > 1 else src; g = GLB(src)
    with tempfile.NamedTemporaryFile(suffix=".glb") as t:
        t.write(subprocess.check_output(["git", "-C", str(R.ROOT), "show", R.BASE])); t.flush(); arms = Arms(t.name)
    first = np.full(len(g.U), -1); first[g.weld[::-1]] = np.arange(len(g.P))[::-1]; dup = np.nonzero(first[g.weld] != np.arange(len(g.P)))[0]
    prop = np.hstack([g.P, g.N, g.UV, g.T]).astype(np.float32); body = M(mf.Mesh(prop, g.F.astype(np.uint32), merge_from_vert=dup.astype(np.uint32), merge_to_vert=first[g.weld[dup]].astype(np.uint32)))
    print("body", body.status(), body.num_tri()); body = body.as_original(); bid = body.original_id(); cut, new, dark = arms.parts(g)
    for x in cut + new + dark: assert x.status() == mf.Error.NoError and x.num_tri(), x.status()
    box, upper, sole, seam = toe(g.U.astype(float)); nw = M.batch_boolean([x.simplify(1.7e-4) for x in new], mf.OpType.Add).simplify(1.7e-4); add = dict(gold=nw, channel=M.batch_boolean(dark, mf.OpType.Add), red=upper, sole=sole, web=seam)
    fresh = lambda v: (lambda q: M(mf.Mesh(np.asarray(q.vert_properties)[:, :3].astype(np.float32), np.asarray(q.tri_verts).astype(np.uint32))).as_original())(v.to_mesh()); add = {k: fresh(v) for k, v in add.items()}; ids = {v.original_id(): k for k, v in add.items()}; ct, box = fresh(M.batch_boolean(cut, mf.OpType.Add)), fresh(box); ids[ct.original_id()], ids[box.original_id()] = 'gold', 'red'; res = body - ct - box
    for v in add.values(): res = res + v
    res = res.simplify(1.5e-5); parts = sorted(res.decompose(), key=lambda q: -q.num_tri()); print("pieces", [q.num_tri() for q in parts][:12])
    res = parts[0]; m = res.to_mesh(); V, F = np.asarray(m.vert_properties), np.asarray(m.tri_verts).astype(int); oid = np.zeros(len(F), int)
    for i, o in enumerate(m.run_original_id): oid[m.run_index[i] // 3:m.run_index[i + 1] // 3] = o
    # atlas swatches
    alb = g.image("albedo"); S = alb.shape[0]; mask = np.zeros((S, S), np.uint8); import cv2
    for t in (g.UV[g.F] * S).round().astype(np.int32): cv2.fillConvexPoly(mask, t, 1)
    dist = distance_transform_edt(np.pad(mask, 1, constant_values=1) == 0)[1:-1, 1:-1]; sw = {}; orm, nor, emi = g.image("orm"), g.image("normal"), g.image("emissive")
    for name in add:
        y, x = np.unravel_index(dist.argmax(), dist.shape); e = int(dist[y, x] * .68); assert e >= S // 256, e; c, me, ro = (R.WEB, .3, .4) if name == 'web' else R.Layer.MAT[name]
        for im, v in ((alb, c), (nor, (128, 128, 255)), (orm, (255, ro * 255, me * 255)), (emi, (0, 0, 0))): f = im.shape[0] / S; im[int((y - e) * f):int((y + e) * f), int((x - e) * f):int((x + e) * f)] = np.round(v)
        sw[name] = ((x + .5) / S, (y + .5) / S, e * .4 / S); Y, X = np.ogrid[:S, :S]; dist = np.minimum(dist, np.maximum(np.hypot(Y - y, X - x) - 1.5 * e, 0)); print("swatch", name, x, y, e)
    for k, im in (("albedo", alb), ("normal", nor), ("orm", orm), ("emissive", emi)): g.set_image(k, im)
    old = oid == bid; P = V[:, :3]; K = F[~old]; n = creased(P, K).reshape(-1, 3); p = P[K].reshape(-1, 3); q = np.repeat(np.array([sw[ids[o]] for o in oid[~old]]), 3, 0)
    ax = np.repeat(np.abs(n.reshape(-1, 3, 3).sum(1)).argmax(1), 3); uv = np.stack([p[np.arange(len(p)), (ax + 1) % 3], p[np.arange(len(p)), (ax + 2) % 3]], 1); uv = q[:, :2] + np.clip(uv / .6, -1, 1) * q[:, 2:3]
    t = np.eye(3)[(ax + 1) % 3]; t = unit(t - n * (t * n).sum(1, keepdims=True)); X = np.hstack([p, n, uv, t, np.ones((len(p), 1))]).astype(np.float32); X, inv = np.unique(X, axis=0, return_inverse=True)
    use, fi = np.unique(F[old], return_inverse=True); O = V[use].copy(); O[:, 3:6] = unit(O[:, 3:6]); O[:, 8:11] = unit(O[:, 8:11] - O[:, 3:6] * (O[:, 8:11] * O[:, 3:6]).sum(1, keepdims=True)); O[:, 11] = np.where(O[:, 11] < 0, -1, 1)
    A = np.vstack([O, X]).astype(np.float32); I = np.vstack([fi.reshape(-1, 3), inv.reshape(-1, 3) + len(O)]).astype(np.uint32); print("faces", len(I), "new", len(K), "verts", len(A))
    at = g.prim["attributes"]; g.P, g.N, g.UV, g.T = A[:, :3], A[:, 3:6], A[:, 6:8], A[:, 8:12]
    for i, x in ((at["POSITION"], g.P), (at["NORMAL"], g.N), (at["TEXCOORD_0"], g.UV), (at["TANGENT"], g.T), (g.prim["indices"], I.reshape(-1, 1))):
        c = g.j["accessors"][i]; c["count"] = len(x); c["byteOffset"] = 0; c["componentType"] = 5125 if x.dtype == np.uint32 else 5126; g.views[c["bufferView"]] = bytearray(np.ascontiguousarray(x).tobytes()); g.j["bufferViews"][c["bufferView"]].pop("byteStride", None)
    for k in ("TEXCOORD_0", "NORMAL", "TANGENT"): [g.j["accessors"][at[k]].pop(z, None) for z in ("min", "max")]
    g.save(out); print("wrote", out)

if __name__ == "__main__": main()
