#!/usr/bin/env python3
"""In-place refinement of models/spider-gwen.glb: local smoothing + repaint locked to the sculpted seams.
Triangles are untouched; UVs change only for sewn or stretched faces that had no usable texels (see rechart).   python3 pipeline/chars/spider-gwen/refine.py [input.glb] [output.glb]
Default input is the committed GLB (git show bb14404:models/spider-gwen.glb). Units are metres; picks are (view az, x mm, y mm)."""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra, maximum_flow
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import trimesh; from trimesh.ray.ray_pyembree import RayMeshIntersector
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "pipeline"))
from glbio import GLB, unit

BASE = "bb14404:models/spider-gwen.glb"
RES = int(os.environ.get("RES", 4096))   # albedo atlas; normal/ORM/emissive are stored at half size
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)
WHITE, BLACK, PINK, WEB, RIM = rgb("ECEDF1"), rgb("0E0E12"), rgb("C8486A"), rgb("A3CBE6"), rgb("8E1238")
MAG, PURPLE, TEAL, SOLE, RUBBER = rgb("C24FC8"), rgb("4A1466"), rgb("2F8583"), rgb("E9E8E2"), rgb("23262B")

FINS = (((270, 68, 688), (270, 45, 723), (270, 22, 735), (180, 61, 733), (180, 38, 714)), ((90, -66, 672), (90, -50, 695), (90, -34, 714), (180, -68, 719), (180, -43, 704)))


# lace strands, object mm: over- and under-crossing runs from eyelet to eyelet (0 = planted shoe, 1 = raised shoe), and the lacing plane normal
LACES = {0: ((0, .68, .73), 2.5, [
        [(31.5, 59.4, 61.9), (23.8, 60.4, 62.2), (16.5, 57.5, 63.5), (12.3, 53.1, 64.5), (8.2, 49.4, 67.4)], [(32.4, 50, 73.9), (24.5, 51.7, 75.5), (14.8, 49.2, 77.8), (9.5, 46, 78.7), (4.9, 41.5, 80.2)],
        [(10.6, 56.2, 57.3), (14.9, 58, 58.7), (19.6, 58.8, 63.7), (25.2, 53.7, 67.9), (30.5, 51.6, 73.4)], [(6.7, 48.2, 69.3), (11.2, 49.4, 71.1), (17.2, 50.2, 77.1), (22.8, 45.8, 80.8), (29.6, 43, 86.3)],
        [(30.8, 42.4, 87.4), (25.3, 43.1, 87.4), (14.1, 41, 90.4), (8.5, 37.6, 91.8), (.8, 35.3, 94.4)], [(3.1, 40.7, 82.3), (8.9, 41.7, 84.9), (14.3, 41.7, 89.1), (21.1, 37.8, 94.1), (29, 36.3, 100.8)],
        [(-1.6, 33.3, 94.1), (12.7, 36.9, 98.5), (30.1, 35.7, 101.1)],
        [(24, 71.9, 47.9), (17.2, 68.4, 49.9), (13.5, 62.6, 50), (13.3, 58.3, 53.5), (10.6, 56.2, 57.3)], [(26.6, 70.1, 51.2), (30.3, 66.9, 53), (32.5, 63.6, 54.4)]]),
    1: ((.16, -.41, .90), 2.5, [
        [(-10.1, 118.7, -218.3), (-18.7, 111.7, -212.6), (-25.9, 107.1, -212.2), (-31, 102.7, -212.4)], [(-8.4, 104, -224.3), (-17.6, 95.2, -216.5), (-26.4, 90.1, -215.2), (-31.5, 86.2, -213.8)],
        [(-7.4, 89.7, -228.2), (-16.6, 82, -220.4), (-26.1, 76.3, -218.3), (-32.1, 71.7, -215.2)], [(-33.1, 71.1, -216), (-20.1, 71.3, -219.7), (-6.8, 74.1, -230.6)],
        [(-30.1, 116.8, -209.9), (-23.6, 116.5, -209.3), (-16.5, 113.3, -213.2), (-12.5, 109.6, -220.4), (-8.9, 105.6, -224.5)], [(-32.1, 101.8, -213.7), (-24.2, 101.4, -212.9), (-18.6, 98.4, -217.1), (-13.8, 94, -221.6), (-9.1, 90.3, -226.9)],
        [(-33.1, 85.8, -215.2), (-25.6, 85.4, -215.4), (-19.2, 82.5, -220.3), (-12.9, 79.4, -226.1), (-7.6, 75.5, -229.6)]])}
# where the strands turn down into the eyelets
ENDS = {0: [[(29.3, 60.3, 61.4), (33.4, 58.6, 60.8), (35, 54.1, 60.7)], [(29.9, 51.8, 73.5), (33.8, 48.7, 73), (34.5, 45.2, 73.4)], [(28.7, 43.1, 86.4), (32.9, 41.4, 86.3), (33.9, 37.8, 87.4)], [(26.6, 36.9, 100.1), (31.2, 35.3, 99.9), (32.8, 32.9, 101.1)],
            [(13.3, 57.1, 59.6), (10.6, 56.2, 54.9), (9.5, 53.4, 54)], [(8.7, 49.3, 69.4), (8.9, 47.4, 64.9), (5.8, 44.9, 67.3)], [(6, 41.9, 80.8), (4.9, 40.2, 77.4), (1.8, 38, 81.4)], [(10.2, 37.3, 96.5), (-.6, 34.5, 94.1), (-2.3, 31.9, 94.3)]],
        1: [[(-8.6, 119.9, -221), (-8.9, 119.5, -225.1)], [(-7.5, 104.3, -227.1), (-8.5, 104.7, -231.8)], [(-7.2, 91.2, -229.3), (-7.2, 92.1, -232.5)], [(-8, 76.2, -230.2), (-5.1, 75.4, -236.3)]]}
# lower edge of the rolled thumb cuff: plane point, normal towards the thumb tip
CUFF = {1: ((.119, .5571, .0419), (-.164, -.747, .644)), -1: ((-.1285, .5557, .0434), (.053, -.734, .677))}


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


def cut(S, src, snk, ok=None, k=6., cat=1., cvx=1.):
    """Min-cut face labelling: True = source side. Boundaries are short and prefer creases. src/snk are face costs (>=1e3 = hard)."""
    a,b,l,cv,cx=S.faces(); e=S.fe; L=np.linalg.norm(S.U[e[:,0]]-S.U[e[:,1]],axis=1); w=L*1e6*np.exp(-k*(cv+cvx*cx))+1
    n=len(S.W); q=np.ones(len(a),bool) if ok is None else ok[a]&ok[b]; A,B,w=a[q],b[q],w[q].astype(np.int64)
    C=sp.csr_matrix((np.r_[w,w,np.minimum(src*1e6,1e9).astype(np.int64)+0,np.minimum(snk*1e6,1e9).astype(np.int64)],(np.r_[A,B,np.full(n,n),np.arange(n)],np.r_[B,A,np.arange(n),np.full(n,n+1)])),(n+2,n+2)).astype(np.int32)
    f=maximum_flow(C,n,n+1); r=(C-f.flow).tocsr(); r.data=np.where(r.data>0,1,0); r.eliminate_zeros(); i=breadth_first_order(r,n,return_predecessors=False); o=np.zeros(n+2,bool); o[i]=True; return o[:n]
def cot(S,U):
    W=S.W; I=[];J=[];V=[]
    for k in range(3):
        i,j,o=W[:,k],W[:,(k+1)%3],W[:,(k+2)%3]; x,y=U[i]-U[o],U[j]-U[o]; c=(x*y).sum(1)/np.maximum(np.linalg.norm(np.cross(x,y),axis=1),1e-12); c=np.clip(c,.02,20)/2; I+=[i,j];J+=[j,i];V+=[c,c]
    A=sp.coo_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),(S.n,S.n)).tocsr(); ar=np.zeros(S.n); t=np.linalg.norm(np.cross(U[W[:,1]]-U[W[:,0]],U[W[:,2]]-U[W[:,0]]),axis=1)/6
    for k in range(3): np.add.at(ar,W[:,k],t)
    return sp.diags(np.asarray(A.sum(1)).ravel())-A, ar
def labels(S, RT):
    """lining / head+neck / outer hood face masks on the crisp original."""
    a,b,l,cv,cx=S.faces(); c,n=S.fc,S.fn; reg=(c[:,1]>.905)&(abs(c[:,0])<.1); ids=np.nonzero(reg)[0]
    loc,ri,_=RT.intersects_location(c[ids]+n[ids]*2e-4,n[ids],multiple_hits=False); D=np.full(len(c),9.); D[ids[ri]]=np.linalg.norm(loc-c[ids[ri]],axis=1)
    q=c-np.stack([0*c[:,0],c[:,1],np.interp(c[:,1],[.9,.95,1,1.06,1.12],[0,.005,.025,.03,.02])],1); q[:,1]=0; r=np.linalg.norm(q,axis=1); s=(n*unit(q)).sum(1)
    head=(((c[:,0]+.001)/.050)**2+((c[:,1]-1.018)/.062)**2+((c[:,2]-.055)/.062)**2)<1.1
    neck=(np.hypot(c[:,0],c[:,2]-.008)<.036)&(c[:,1]<.99)&(c[:,1]>.93)
    src=np.where(reg&(s<-.1)&(D<.2)&~head&~neck,.004*np.ones(len(c)),0); lap=[S.hit(0,*p) for p in ((-30,941),(-24,935),(-35,944),(26,942),(20,934),(14,932),(22,942),(34,950),(-32,952))]; src[lap]=1e3
    A=np.linalg.norm(np.cross(S.U[S.W[:,1]]-S.U[S.W[:,0]],S.U[S.W[:,2]]-S.U[S.W[:,0]]),axis=1)/2; src=np.where(src<1e3,src*(A>0)*np.sqrt(A)/.002,src)
    snk=np.where(~reg|((s>.25)&(D>.2)&(c[:,1]>.965))|(head&(s>.2)),1e3,0); 
    for z in ((0,0,1030),(0,0,945),(0,8,960),(0,-12,955),(0,0,900),(0,-60,925),(0,60,925),(0,-62,960),(0,68,960),(180,0,960),(180,30,950),(180,-40,950),(270,20,960),(90,0,960),(0,-55,940),(0,60,945)): snk[S.hit(*z)]=1e3
    snk[lap]=0; lin=cut(S,src,snk,cvx=.7)
    m=~(lin[a]|lin[b]); lab=connected_components(sp.coo_matrix((np.ones(m.sum()),(a[m],b[m])),(len(c),)*2),False)[1]; hd=(lab==lab[S.hit(0,0,1030)])
    m=lin[a]&lin[b]; lab=connected_components(sp.coo_matrix((np.ones(m.sum()),(a[m],b[m])),(len(c),)*2),False)[1]; lin&=lab==lab[S.hit(0,-24,935)]
    return lin,hd&~lin,src,snk

def chain(S, sel, other=None):
    """Longest ordered vertex loop between face set sel and its complement (optionally only faces of `other`)."""
    a,b=S.faces()[:2]; q=sel[a]!=sel[b]
    if other is not None: q&=np.where(sel[a],other[b],other[a])
    e=S.fe[q]; adj={}
    for i,j in e: adj.setdefault(i,[]).append(j); adj.setdefault(j,[]).append(i)
    best=[]; seen=set()
    for s0 in adj:
        if s0 in seen: continue
        v=[s0]; seen.add(s0); 
        while True:
            n=[x for x in adj[v[-1]] if x not in seen]
            if not n: break
            v.append(n[0]); seen.add(n[0])
        if len(v)>len(best): best=v
    return np.array(best)
def hoodshape(S, lin, hd):
    """Radial low-pass of the hood shell + rounded opening; the lining follows the outer shell."""
    U0=S.U.copy(); W=S.W; hov=np.zeros(S.n,bool); hov[W[hd]]=True; lv=np.zeros(S.n,bool); lv[W[lin]]=True
    rim=chain(S,lin,~hd); P=U0[rim]; print("rim",len(rim),np.linalg.norm(P[0]-P[-1]))
    # rim: smooth along its length, strength fading out toward the V
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([P,P[:1]]),axis=0),axis=1))]; t=np.arange(0,L[-1],.0005); Q=np.stack([np.interp(t,L,np.r_[P[:,k],P[0,k]]) for k in range(3)],1); Q0=Q.copy()
    A=gaussian_filter1d(Q,.021/.0005,axis=0,mode="wrap"); B=gaussian_filter1d(Q,.007/.0005,axis=0,mode="wrap"); up=ss(1.0,1.03,Q[:,1])[:,None]; w=gaussian_filter1d(ss(.925,.945,Q[:,1]),20,mode="wrap")[:,None]
    Q=Q+(B+(A-B)*up-Q)*w; Q[:,1]+=.0045*ss(1.03,1.075,Q0[:,1]); Q[:,2]+=.001*up[:,0]; d=Q-Q0; dr=np.stack([np.interp(L[:-1],t,d[:,k]) for k in range(3)],1); print("rim move mm",np.linalg.norm(dr,axis=1).max()*1e3)
    # geodesic spread over hood shell
    body=~lv&~hov; G=S.graph(S.l); D,_,near=dijkstra(G,indices=rim,min_only=True,return_predecessors=True,limit=.06); pos=np.full(S.n,-1); pos[rim]=np.arange(len(rim)); ok=near>=0
    f=np.zeros((S.n,3)); f[ok]=dr[pos[near[ok]]]*np.exp(-(D[ok]/.022)**2)[:,None]; f[hov]=0
    f=np.where(hov[:,None],0,f); 
    for _ in range(20): f2=S.L@f; f=np.where((np.minimum(D,1)<.001)[:,None]|hov[:,None],f,f2)
    U=U0+f
    # outer shell: r(direction) low-passed
    x,y,z=U.T; sh=S.pick; seeds=[S.hit(180,*q) for q in ((0,1000),(30,960),(-40,960),(0,1080),(0,930))]+[S.hit(a,0,q) for a in (90,270) for q in (960,1000,1050)]; bd=[S.hit(180,*q) for q in ((0,905),(50,915),(-55,915))]+[S.hit(0,*q) for q in ((-75,915),(75,915),(0,900),(-40,915),(40,918))]+[S.hit(90,-10,920),S.hit(270,10,920)]
    snk=np.zeros(len(W)); snk[bd]=1e3; snk[lin|hd]=1e3; snk[S.fc[:,1]<.905]=1e3; src=np.zeros(len(W)); src[seeds]=1e3; src[(S.fc[:,1]>.97)&~lin&~hd]=1e3; snk[src>0]=0
    out=cut(S,src,snk,k=8,cvx=0); ov=np.zeros(S.n,bool); ov[W[out]]=True; inn=np.ones(S.n,bool); inn[W[~out]]=False
    i=np.nonzero(ov)[0]; low=np.nonzero(ov&~inn&~lv)[0]; fade=ss(-.003,.008,dijkstra(G,indices=low,min_only=True))*ss(.004,.018,np.minimum(D,1))*ov; V=U.copy()
    for sg,bl in ((.015,.011),(.011,.009)):
        x,y,z=V.T; C=np.stack([0*y-.001,np.minimum(y,1.045),np.interp(y,[.92,1.0,1.045],[-.012,-.008,-.002])],1); dv=V-C; r=np.linalg.norm(dv,axis=1); dv/=r[:,None]
        Lc,ar=cot(S,V); Ls=Lc[i][:,i]; Ls=Ls-sp.diags(np.asarray(Ls.sum(1)).ravel()); r2=r.copy(); r2[i]=splu((sp.diags(ar[i])+sg**2/2*Ls+bl**4/4*Ls@sp.diags(1/ar[i])@Ls).tocsc()).solve(ar[i]*r[i])
        V=V+dv*((r2-r)*fade)[:,None]
    Sv=S.U; S.U=V; S.smooth(S.blur(fade,2)*fade,12); V=S.U; S.U=Sv; S.update(); dm=V-U; print("shell mm",np.linalg.norm(dm,axis=1).max()*1e3); d=f+dm
    T=cKDTree(U0[ov]); dd,k=T.query(U0[lv],k=12); ww=np.exp(-(dd/(dd[:,:1]+.002))**2); dl=dm[ov][k]; d[lv]=f[lv]+(dl*ww[...,None]).sum(1)/ww.sum(1)[:,None]
    d[lv]*=ss(.925,.94,U0[lv,1])[:,None]; keep=lv&~ov
    for _ in range(12): d2=S.L@d; d[keep]=d2[keep]
    d[hov]=0; V=U0+d
    # keep the lining at least ~1.5 mm under the shell
    lo=np.nonzero(keep&(np.minimum(D,1)>.004)&(U0[:,1]>.94))[0]; oi=np.nonzero(ov&(np.minimum(D,1)>.002))[0]; dd,k=cKDTree(U0[oi]).query(U0[lo],k=8); k=oi[k]
    good=(dd<.010)&((S.N[k]*S.N[lo][:,None]).sum(2)<-.4); t0=((U0[lo][:,None]-U0[k])*S.N[k]).sum(2); good&=t0<0; ow=np.where(good,np.exp(-(dd/(dd[:,:1]+.001))**2),0); q=ow.sum(1)>.2; lo,k,ow,t0=lo[q],k[q],ow[q],t0[q]; ow/=ow.sum(1)[:,None]; t0=(t0*ow).sum(1)
    for _ in range(6):
        S.U=V; S.update(); t=(((V[lo][:,None]-V[k])*S.N[k]).sum(2)*ow).sum(1); m=np.zeros(S.n); m[lo]=np.clip(t-np.maximum(t0,-.0018),0,.003); 
        if m.max()<2e-4: break
        N=unit((S.N[k]*ow[...,None]).sum(1)); c=np.zeros((S.n,3)); c[lo]=-N*m[lo,None]; c=np.where((m>0)[:,None],c,S.L@c*(keep&(np.minimum(D,1)>.004))[:,None]); V=V+c
    print("lining push",m.max()*1e3); S.U=U0; S.update(); return V, dict(rim=rim,out=out,lv=lv,ov=ov)
def shoelabels(S, k, RT):
    """Min-cut labels for one shoe: leg, sidewall/sole, toecap, laces, upper (bool face masks)."""
    c,U,W=S.fc,S.U,S.W; S.faces(); roi=((c[:,1]<.118)&(c[:,2]>-.06)) if k==0 else ((c[:,1]<.215)&(c[:,2]<-.13)); i=np.nonzero(roi)[0]
    A=np.linalg.norm(np.cross(U[W[:,1]]-U[W[:,0]],U[W[:,2]]-U[W[:,0]]),axis=1)/2; h=np.zeros(len(c))
    for f,nb in zip(i,cKDTree(c[i]).query_ball_point(c[i],.0065)): nb=i[nb]; nb=nb[S.fn[nb]@S.fn[f]>-.2]; h[f]=(c[f]-(c[nb]*A[nb,None]).sum(0)/A[nb].sum())@S.fn[f]
    loc,ri,_=RT.intersects_location(c[i]-S.fn[i]*1e-4,-S.fn[i],multiple_hits=False); th=np.full(len(c),9.); th[i[ri]]=np.linalg.norm(loc-c[i[ri]],axis=1)
    if k == 0:
        axis = np.array([[.012, .034, .092], [.018, .055, .068], [.023, .074, .050], [.026, .082, .045]]); tail = [(0, 42, 50), (0, 41, 60), (0, 13, 60), (0, 46, 75), (0, 7, 75), (0, 24, 77), (40, 0, 48), (40, 5, 75), (320, 36, 60)]
        teal = [(0, 40, 26), (0, 20, 90), (0, 38, 90), (40, 20, 50), (40, 10, 80), (40, 20, 75), (40, -25, 38), (40, -40, 25), (90, 0, 60), (90, 5, 40), (180, -20, 60), (180, -20, 84), (270, 0, 60), (270, 20, 40), (320, 20, 65), (320, 30, 40), (320, 60, 23), (320, 35, 86), (90, 0, 86), (270, -5, 84), (0, 22, 90), (40, -5, 90), (320, 38, 92), (320, 20, 80), (320, 12, 80), (40, 20, 87), (40, 8, 88)]
        cap = [(0, 12, 22), (0, -2, 20), (0, 26, 20), (0, 12, 30)]; side = [(0, 12, 8), (0, -5, 8), (0, 33, 8), (40, 0, 12), (40, 35, 28), (320, 40, 10), (320, 15, 28), (90, -20, 15), (180, -20, 27), (270, 0, 25), (270, 40, 8)]
        leg = [(0, 20, 106), (180, -20, 106), (90, 0, 106), (270, 0, 106), (40, 5, 98), (40, 10, 97), (320, 25, 98), (0, 20, 98), (180, -20, 98)]
    else:
        axis = np.array([[-.022, .068, -.215], [-.019, .092, -.205], [-.016, .115, -.195], [-.014, .132, -.186]]); tail = [(310, -228, 124), (310, -225, 125), (0, -40, 120), (0, -30, 125), (0, -32, 136), (60, 190, 127), (60, 155, 136), (60, 185, 136), (310, -200, 119), (310, -190, 122), (310, -172, 137)]
        teal = [(0, -40, 100), (0, -45, 140), (0, -30, 150), (0, -22, 155), (60, 170, 155), (60, 195, 150), (60, 205, 110), (60, 200, 90), (60, 190, 160), (310, -205, 130), (310, -195, 100), (310, -190, 150), (310, -185, 165), (310, -210, 160), (0, -40, 80), (180, 20, 172), (180, 12, 165), (0, -42, 85), (0, -43, 72), (0, -41, 63), (310, -200, 80), (310, -196, 66), (60, 165, 158), (60, 206, 150), (60, 207, 130), (60, 204, 165), (60, 210, 115), (60, 197, 66), (0, -12, 66), (90, 220, 130), (270, -220, 130)]
        cap = [(0, -28, 40), (0, -25, 50), (0, -15, 50), (0, -35, 42), (60, 185, 52)]; side = [(0, -53, 90), (0, -58, 140), (0, -45, 40), (60, 222, 100), (60, 221, 140), (310, -225, 120), (310, -232, 160), (0, -30, 32), (90, 255, 110), (270, -245, 110)]
        leg = [(60, 170, 175), (60, 165, 168), (310, -170, 185), (310, -172, 172), (180, 5, 205), (180, 15, 190), (180, 10, 185), (90, 190, 190), (0, -25, 168)]

    P=lambda Q: np.array([S.hit(*q,lambda C: roi) for q in Q]); hard=lambda q: (lambda o:(o.__setitem__(q,1e3),o)[1])(np.zeros(len(c)))
    d=np.min([np.linalg.norm(c-(a*(1-t)+b*t),axis=1) for a,b in zip(axis,axis[1:]) for t in np.linspace(0,1,6)],0)
    P=lambda Q,P=P: P(Q).astype(int); T_,C_,S_,L_,TL=P(teal),P(cap),P(side),P(leg),P(tail); al=np.r_[T_,C_,S_,TL]
    src=hard(L_); src[(c[:,1]>.112 if k==0 else c[:,1]>.21)&roi]=1e3; src[~roi]=1e3; snk=hard(al); lg=cut(S,src,snk,k=9,cvx=0)
    src=hard(np.r_[S_]); snk=hard(np.r_[T_,TL,C_]); snk[lg]=1e3; sd=cut(S,src,snk,k=9,cvx=.5)
    src=hard(C_); snk=hard(np.r_[T_,TL]); snk[lg]=1e3; q=sd; snk[S_]=1e3; cp=cut(S,src,snk,k=9,cvx=.5)&~sd&~lg
    ax=axis[-1]; bow=(np.linalg.norm(c-ax,axis=1)<(.034 if k==0 else .044))&(th<.0048)&(c[:,1]<(.0865 if k==0 else .146)); near=(d<(.021 if k==0 else .024))&(c[:,1]<(.0835 if k==0 else .144))
    lace=(np.where(near,np.clip((h-.00016)/.0004,-1,1.5),-1)*1.); lace=np.where(bow,1.2,lace); u=A/.004*1.2; src=np.where(lace>0,lace*u,0); snk=np.where(lace<0,-lace*u,0)+hard(T_)*0; src[TL]=1e3; snk[lg|sd|cp]=1e3; src[lg|sd|cp]=0
    nn,hw,runs=LACES[k]; nn=unit(np.array(nn,float)); D=np.full(len(c),9.)                # distance to the strand runs, seen along the lacing normal
    for r in runs:
        r=np.array(r)/1000; t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(r,axis=0),axis=1))]; q=np.arange(0,t[-1],.0003); Q=np.stack([gaussian_filter1d(np.interp(q,t,r[:,j]),6,mode="nearest") for j in range(3)],1); _=0
        d,j=cKDTree(Q-np.outer(Q@nn,nn)).query(c-np.outer(c@nn,nn)); D=np.minimum(D,np.where(abs((c-Q[j])@nn)<.0055,d,9.))
    for r in ENDS[k]:
        for A_,B_ in zip(np.array(r[:-1])/1000,np.array(r[1:])/1000): q=np.clip((c-A_)@(B_-A_)/((B_-A_)@(B_-A_)),0,1); D=np.minimum(D,np.linalg.norm(c-A_-q[:,None]*(B_-A_),axis=1))
    lo=near&~bow&(c[:,1]<(.0665 if k==0 else .1205)); D=np.where(roi,D,9.); src=np.where(lo,0,src); snk=np.where(lo,0,snk); hw/=1000; on=D<hw*.66; src[on&~(lg|sd|cp)]=1e3; snk[on]=np.where((lg|sd|cp)[on],1e3,0); snk[lo&(D>hw*1.18)]=1e3; src[lo&(D>hw*1.18)]=0
    for A_,B_ in (((15.5,74.1,46.6),(11.4,65.9,46)),((11.4,65.9,46),(8.6,52,45.6)),((32.7,72.8,51.8),(37.9,62.1,52.5)),((37.9,62.1,52.5),(39.8,46.5,50.4))) if k==0 else ():      # bow tails hang over the lacing
        A_,B_=np.array(A_)/1000,np.array(B_)/1000; q=np.clip((c-A_)@(B_-A_)/((B_-A_)@(B_-A_)),0,1); q=np.linalg.norm(c-A_-q[:,None]*(B_-A_),axis=1); sh=lg|sd|cp; snk[(q<.0052)&~sh]=0; src[(q<.0026)&~sh]=1e3; q=(q>.0034)&(q<.0060)&(D>hw)&~sh&(c[:,1]<.0635)&((c[:,0]-A_[0])*(1 if A_[0]<.02 else -1)>-.004*(A_[0]<.02)-.0005); snk[q]=1e3; src[q]=0
    if k==0: q=(np.min([np.linalg.norm(c-np.array(p)/1000,axis=1) for p in ((38.2,49.6,52.5),(39.3,46.5,52.1),(38.1,50.6,51.6))],0)<.0014)&~sh; snk[q]=1e3; src[q]=0
    src[(snk>=1e3)&(D>=hw*.66)]=np.minimum(src[(snk>=1e3)&(D>=hw*.66)],0); lc=cut(S,src,snk,k=4,cvx=0)&~(lg|sd|cp); return dict(roi=roi,leg=lg&roi,side=sd&roi&~lg,cap=cp,lace=lc,teal=roi&~(lg|sd|cp|lc),h=h)


class Painter:
    def __init__(s, src):
        s.g = GLB(src); s.S = Surf(s.g); s.S0 = Surf(s.g); s.arms = {}; s.RT = RayMeshIntersector(trimesh.Trimesh(s.g.P, s.g.F, process=False), scale_to_box=True)      # S0 keeps the crisp original for seam tracing

    def geometry(s):
        S = s.S; U0 = S.U.copy(); x, y, z = S.U.T
        s.lin, s.hd = labels(s.S0, s.RT)[:2]; S.U, s.info = hoodshape(S, s.lin, s.hd); S.update()                       # rounded opening, soft cloth back, lining follows
        w = np.zeros(S.n); w[S.W[s.lin]] = 1; w[S.W[~s.lin]] = 0; w *= ss(.945, .957, y); S.smooth(S.blur(w, 2) * (w > 0), 25)      # old web grooves in the lining
        w = np.zeros(S.n); w[s.info["ov"]] = 1; S.smooth(w * ss(.040, .014, abs(x)) * ss(-.02, -.035, z) * ss(.935, .955, y) * ss(1.09, 1.06, y), 45); x, y, z = S.U.T      # centre ridge of the hood back
        e = np.zeros(S.n); a, b, *_ = s.S0.faces(); q = s.info["out"]; m = (q[a] != q[b]) & ~(s.lin[a] | s.lin[b]); e[s.S0.fe[m]] = 1; S.smooth(np.clip(S.blur(e, 2) * 2, 0, 1) * ss(.03, .045, abs(x)), 8, .5)   # spiky shoulder/hood crease
        x, y, z = S.U.T; wr = np.zeros(S.n)
        for c, r in (((.068, .845, .045), .036), ((.045, .765, .045), .032), ((-.045, .770, .045), .032), ((-.055, .838, .035), .026), ((-.014, 1.061, .10), .013), ((.029, 1.060, .10), .013)):   # pinched folds at bust side / waist
            wr = np.maximum(wr, ss(1, .55, np.linalg.norm((S.U - c) / r, axis=1)))
        S.smooth(wr * ((y < .872) | (y > 1.04)) * (abs(x) < .082) * ((y < 1) | (z > .06)), 30)
        for sg in (1, -1):                                                   # forearm panel grooves -> flat glove, hems stay
            A = s.arm(sg); wa = np.zeros(S.n); cu = np.interp(A["th"], *A["cuff"]); q = S.U[A["id"], 1]
            wa[A["id"]] = ss(cu - .006, cu - .012, q) * ss(A["hem"] + .002, A["hem"] + .005, q) * (1 - ss(.578, .570, q) * ss(20, 0, A["th"]) * ss(-150, -130, A["th"]))
            S.smooth(S.blur(wa, 2) * (wa > 0), 30)
        s.fingers(); s.relax(); x, y, z = S.U.T; w = np.zeros(S.n); noarm = np.ones(S.n, bool)
        for sg in (1, -1): noarm[s.arm(sg)["id"]] = False
        for q in FINS:
            K = [s.S0.pick(*p, (lambda P: noarm & (abs(P[:, 0]) < .1))) for p in q]; Q = S.U[K]; Q = np.vstack([np.linspace(A, B, 40) for A, B in zip(Q, Q[1:])]); w = np.maximum(w, ss(.011, .006, cKDTree(Q).query(S.U)[0]))
        for sg in (1, -1): w[s.arm(sg)["id"]] = 0
        S.smooth(w, 14, .5); w = np.clip(S.blur((S.cc > .3) * 1., 1) * 1.5, 0, 1) * ss(.13, .15, y) * ss(.98, .96, y); w[(y < .215) & (z < -.13)] = 0
        for i, *_ in s.fing: w[i] = 0
        S.smooth(w, 4, .4)
        w = np.zeros(S.n)
        for c, r in ((S.U[s.S0.pick(0, 24, 915)], .008), ((.068, .892, .035), .017), ((.029, .877, .099), .008)): w = np.maximum(w, ss(1, .35, np.linalg.norm(S.U - c, axis=1) / r))   # slit end, armpit pinch
        S.smooth(w, 35, .5); x, y, z = S.U.T
        body = ss(.11, .13, y); body[(y < .215) & (z < -.13)] = 0
        S.smooth(body * .8, 3, .5, -.52)                                     # Taubin: remove decimation chatter
        print("max move mm", np.abs(S.U - U0).max() * 1000); s.g.set_positions(S.U); s.g.U = S.U.astype(np.float32)

    def fingers(s):
        """Gentle taper and joint swell; keeps (axis coordinate, dorsal weight) for the crease lines."""
        S = s.S; s.fing = []
        for sg in (1, -1):
            A = s.arm(sg); ids = A["id"]; ok = np.zeros(S.n, bool); ok[ids] = S.U[ids, 1] < A["hem"] - .004; th = np.zeros(S.n, bool); th[ids] = (S.U[ids, 2] > .031) & (S.U[ids, 1] < .5535) & (S.U[ids, 0] * sg < (.128 if sg > 0 else .133)); 
            for sel in (ok & ~th, th):
                a, b = S.E.T; m = sel[a] & sel[b]; lab = connected_components(sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (S.n, S.n)), False)[1]; lab[~sel] = -1
                for l in np.unique(lab[sel]):
                    i = np.nonzero(lab == l)[0]
                    if len(i) < 60: continue
                    P = S.U[i]; c = P.mean(0); ax = np.linalg.svd(P - c, full_matrices=False)[2][0]; ax *= -np.sign(ax[1]); t = (P - c) @ ax; t0, t1 = t.min(), t.max(); u = (t - t0) / (t1 - t0); s.fing.append((i, u, t1 - t0, ax, sg)); print("finger", sg, len(i), "len mm", round((t1 - t0) * 1000, 1), c.round(3))
                    k = np.arange(0, 1.01, .05); C = np.array([[np.median(P[abs(u - q) < .06] @ e) if (abs(u - q) < .06).any() else np.nan for e in np.eye(3)] for q in k]); C = gaussian_filter1d(np.where(np.isnan(C), c, C), 2, axis=0, mode="nearest"); cc = np.stack([np.interp(u, k, C[:, q]) for q in range(3)], 1); d = P - cc; d -= np.outer(d @ ax, ax)
                    g = lambda q, w: np.exp(-((u - q) / w) ** 2); f = -.02 - .09 * ss(.55, .95, u) + .055 * (g(.36, .08) + g(.68, .07)) - .03 * g(.52, .08); S.U[i] += d * (f * ss(.0, .15, u) * ss(1.02, .93, u))[:, None]
        S.update()

    def relax(s, it=80):
        """Slide forearm vertices along the surface until edge lengths match their UV lengths (even texel density)."""
        S, g = s.S, s.g; w = np.zeros(S.n)
        for sg in (1, -1): A = s.arm(sg); i = A["id"]; q = S.U[i, 1]; w[i] = ss(np.interp(A["th"], *A["cuff"]) - .001, np.interp(A["th"], *A["cuff"]) - .004, q) * ss(A["hem"] + .001, A["hem"] + .004, q)
        e = np.sort(np.vstack([S.W[:, [0, 1]], S.W[:, [1, 2]], S.W[:, [2, 0]]]), 1); f = np.vstack([g.F[:, [0, 1]], g.F[:, [1, 2]], g.F[:, [2, 0]]]); L = np.linalg.norm(g.UV[f[:, 0]] - g.UV[f[:, 1]], axis=1); m = (w[e] > 0).any(1); e, L = e[m], L[m]
        tar = L * np.median(np.linalg.norm(S.U[e[:, 0]] - S.U[e[:, 1]], axis=1) / np.maximum(L, 1e-9)); a, b = e.T; F = np.nonzero((w[S.W] > 0).any(1))[0]; ref = trimesh.Trimesh(S.U, S.W[F], process=False); tr = cKDTree(ref.triangles_center); n0 = S.N.copy(); U = S.U.copy(); cnt = np.bincount(e.ravel(), minlength=S.n)
        for k in range(it):
            d = U[b] - U[a]; l = np.linalg.norm(d, axis=1) + 1e-9; c = d * (.5 * (l - tar) / l)[:, None]; m = np.zeros((S.n, 3)); np.add.at(m, a, c); np.add.at(m, b, -c); m /= np.maximum(cnt, 1)[:, None]; m -= n0 * (m * n0).sum(1, keepdims=True); U = U + m * w[:, None]
            if k % 10 == 9:                                                  # back onto the surface
                i = np.nonzero(w > 0)[0]; j = tr.query(U[i], k=8)[1]; q = trimesh.triangles.closest_point(np.repeat(ref.triangles[j], 1, 0).reshape(-1, 3, 3), np.repeat(U[i], 8, 0)).reshape(len(i), 8, 3); z = np.linalg.norm(q - U[i][:, None], axis=2).argmin(1); U[i] = q[np.arange(len(i)), z]; n0[i] = ref.face_normals[j[np.arange(len(i)), z]]
        W = S.W; fn = lambda U: np.cross(U[W[:, 1]] - U[W[:, 0]], U[W[:, 2]] - U[W[:, 0]]); f0 = fn(S.U); a0 = np.linalg.norm(f0, axis=1)
        for k in range(40):                                                  # back off wherever a face folds or collapses
            f1 = fn(U); bad = ((f1 * f0).sum(1) < .45 * np.linalg.norm(f1, axis=1) * a0) | (np.linalg.norm(f1, axis=1) < .25 * a0); bad &= (w[W] > 0).any(1)
            if not bad.any(): break
            m = np.zeros(S.n); m[W[bad]] = 1; m = np.clip(S.blur(m, 2) * 2, 0, 1) * .5; U = U + (S.U - U) * m[:, None]
        print("relax backoff", k, bad.sum()); print("relax mm", np.linalg.norm(U - S.U, axis=1).max() * 1000); S.U = U; S.update()
        for sg in (1, -1): A = s.arms[sg]; A["th"], A["r"] = s.cyl(sg, S.U[A["id"]])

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

    def big(s, sel, area=2e-4):
        """Drop small islands of a face set."""
        a, b = s.S0.faces()[:2]; m = sel[a] & sel[b]; n = len(sel); lab = connected_components(sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (n, n)), False)[1]; T = s.S0.U[s.S0.W]
        A = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; return sel & (np.bincount(lab, A)[lab] > area)

    def edge(s, sel, sig=.001, aa=.0003, near=.0015, inset=0., local=False):
        """AA mask of a face set whose outline is smoothed along its length."""
        S = s.S; W = S.W; e = np.vstack([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]); f = np.tile(np.arange(len(W)), 3); key = e[:, 0] * S.n + e[:, 1]; o = np.argsort(key); tw = f[o[np.searchsorted(key[o], e[:, 1] * S.n + e[:, 0])]]
        B = e[sel[f] & ~sel[tw]]; nx = {}; Ps, Ts = [], []
        for a, b in B: nx.setdefault(a, []).append(b)
        while nx:
            a = next(iter(nx)); v = [a]
            while v[-1] in nx:
                q = nx[v[-1]]; b = q.pop()
                if not q: del nx[v[-1]]
                v.append(b)
            P = S.U[v]; L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
            if L < .003: continue
            P, T = resample(P, [], min(sig, L / 12), .0002); Ps.append(P); Ts.append(T)
        P, T = np.vstack(Ps), np.vstack(Ts); d, i = cKDTree(P).query(s.p, distance_upper_bound=.006); hit = np.isfinite(d); i = np.where(hit, i, 0); side = ((s.p - P[i]) * np.cross(s.nr, T[i])).sum(1); lab = sel[s.f]; s.ed = d
        if local:                                                            # ignore the outline on surfaces that merely pass close by
            v = np.zeros(S.n, bool); v[B.ravel()] = True; v = S.L @ (v | (S.L @ v.astype(float) > 0)).astype(float) > 0; hit = hit & v[s.vi].any(1)
        if local: hit = hit & (((side > 0) == lab) | (d < .0005))
        return ss(-aa, aa, np.where(hit & (d < near), side, np.where(lab, 1., -1.)) - inset)

    def tex(s, v): v = np.asarray(v, np.float32); return sum(v[s.vi[:, k]] * s.bc[:, k] for k in range(3))

    def rechart(s, den=6000.):
        """Sewn faces (all UVs at 0,0) and badly stretched faces get their own small isometric charts in free atlas space, next to a neighbour's chart."""
        g = s.g; T = g.P[g.F].astype(float); uv = g.UV[g.F] * 4096.; E = np.linalg.norm(np.roll(T, -1, 1) - T, axis=2); k = E.argmax(1); I = np.arange(len(T)); r = (k[:, None] + np.arange(3)) % 3; T = T[I[:, None], r]; u = uv[I[:, None], r]      # longest edge first
        L = E.max(1) + 1e-9; X = (T[:, 1] - T[:, 0]) / L[:, None]; v = T[:, 2] - T[:, 0]; a = (v * X).sum(1); h = np.linalg.norm(v - a[:, None] * X, axis=1) + 1e-9; ar = L * h / 2
        ux = (u[:, 1] - u[:, 0]) / L[:, None]; sv = np.linalg.svd(np.stack([ux, (u[:, 2] - u[:, 0] - a[:, None] * ux) / h[:, None]], 2), compute_uv=False)
        zero = abs(uv).max((1, 2)) < 1; bad = zero | ((sv[:, 1] < 1300) & (ar > 1e-7)); w = np.ones(len(T), bool); w[bad] = False; ctr = T.mean(1); tr = cKDTree(ctr[w]); near = np.nonzero(w)[0][tr.query(ctr)[1]]
        m = g.raster(4096)["mask"]; occ = (gaussian_filter(m.astype(np.float32), 2.5, truncate=2) > 0).reshape(512, 8, 512, 8).any((1, 3)); F = g.F.copy(); nP, nU = [], []; n0 = len(g.P); lost = 0
        for f in sorted(np.nonzero(bad)[0], key=lambda f: -L[f]):
            c = uv[near[f]].mean(0) / 8; sc = min(den, 76 / L[f])
            while True:
                bw, bh = int(np.ceil((L[f] * sc + 9) / 8)), int(np.ceil((h[f] * sc + 9) / 8)); I_ = np.pad(np.cumsum(np.cumsum(occ, 0), 1), ((1, 0), (1, 0))); q = I_[bh:, bw:] - I_[:-bh, bw:] - I_[bh:, :-bw] + I_[:-bh, :-bw]; y, x = np.nonzero(q == 0)
                if len(y) or sc < 1500: break
                sc *= .8
            if not len(y): lost += 1; continue
            j = np.hypot(y - c[1], x - c[0]).argmin(); y, x = y[j], x[j]; occ[y:y + bh, x:x + bw] = True; o = np.array([x * 8 + 4.5, y * 8 + 4.5]); q = np.array([[0, 0], [L[f] * sc, 0], [a[f] * sc, h[f] * sc]]) + o; j = (k[f] + np.arange(3)) % 3
            nP.append(g.F[f][j]); nU.append(q / 4096); F[f][j] = n0 + 3 * (len(nP) - 1) + np.arange(3)
        src = np.r_[np.arange(n0), np.concatenate(nP)]; UV = np.vstack([g.UV, np.vstack(nU)]); use, inv = np.unique(F, return_inverse=True); F = inv.reshape(-1, 3); src = src[use]; print("rechart", bad.sum(), "zero", zero.sum(), "lost", lost, "verts", len(g.P), "->", len(use)); assert len(use) < 65535
        s.newf = bad; g.F = F; g.UV = UV[use].astype(np.float32); g.P, g.N, g.T, g.weld = g.P[src], g.N[src], g.T[src], g.weld[src]; at = g.prim["attributes"]
        for key, x in ((at["POSITION"], g.P), (at["NORMAL"], g.N), (at["TEXCOORD_0"], g.UV), (at["TANGENT"], g.T)): A = g.j["accessors"][key]; A["count"] = len(x); g.views[A["bufferView"]] = bytearray(x.nbytes); g._put(key, x)
        g._put(g.prim["indices"], F.reshape(-1, 1)); g.tangents()

    def raster(s):
        g = s.g; m = g.raster(RES); hit = np.zeros(len(g.F), bool); hit[m["fid"][m["mask"]]] = True; k = np.nonzero(~hit)[0]          # sub-texel faces get their centroid texel
        c = np.clip((g.UV[g.F[k]].mean(1) * RES - .5).round().astype(int), 0, RES - 1); q = ~m["mask"][c[:, 1], c[:, 0]]; k, c = k[q], c[q]
        m["mask"][c[:, 1], c[:, 0]] = True; m["fid"][c[:, 1], c[:, 0]] = k; m["pos"][c[:, 1], c[:, 0]] = g.P[g.F[k]].mean(1); m["nrm"][c[:, 1], c[:, 0]] = unit(g.N[g.F[k]].mean(1)); s.mask = m["mask"]; s.p, s.nr = m["pos"][s.mask], m["nrm"][s.mask]; s.f = m["fid"][s.mask]
        s.vi = s.S.W[s.f]; A, B, C = (s.S.U[s.vi[:, k]] for k in range(3)); e1, e2, d = B - A, C - A, s.p - A
        a, b, c, u, v = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1), (d * e1).sum(1), (d * e2).sum(1); q = a * c - b * b + 1e-30
        y, z = (c * u - b * v) / q, (a * v - b * u) / q; s.bc = np.clip(np.stack([1 - y - z, y, z], 1), 0, 1).astype(np.float32); s.vi = s.vi.astype(np.int32)

    def paint(s):
        s.raster(); S, p, n = s.S0, s.p, s.nr; x, y, z = p.T; pk = S.pick; N = len(p)
        noarm = np.ones(S.n, bool); noarm[s.arm(1)["id"]] = noarm[s.arm(-1)["id"]] = False
        R, L, H = (lambda P: P[:, 0] < .080), (lambda P: P[:, 0] > -.070), (lambda P: noarm & (abs(P[:, 0]) < .1))
        # torso: V yoke -> armpit band -> back arch -> armpit band
        c = [pk(0, *q) for q in ((-34, 909), (-55, 883), (-4, 857), (45, 890), (24, 915))]
        r = [pk(90, *q, R) for q in ((-62, 900), (-50, 882), (-38, 877))] + [pk(180, -78, 880)]
        l = [pk(180, *q) for q in ((-50, 899), (-10, 911), (35, 895), (64, 868))] + [pk(270, *q, L) for q in ((-13, 866), (33, 873), (47, 892))]
        torso = s.loop(c + r + l, c, .003, inside=pk(0, 0, 800), ok=noarm); s.dt = s.last[0]
        torso = torso * ss(.0034, .0040, np.linalg.norm(p - s.S.U[c[4]], axis=1))       # clean end of the ragged slit
        wing = np.zeros(N)
        for front, back in (([(270, 68, 688), (270, 45, 723), (270, 22, 730)], [(180, 61, 728), (180, 38, 714), (180, 58, 738), (270, 22, 740), (270, 50, 726)]),
                            ([(90, -66, 672), (90, -50, 695), (90, -34, 709)], [(180, -68, 714), (180, -43, 704), (180, -65, 725), (90, -34, 719), (90, -55, 700)])):
            ids = [pk(*q, H) for q in front + back]; 
            wing = np.maximum(wing, s.loop(ids, (ids[0], ids[4]), .0045, ok=noarm))
        wing *= abs(x) > .03
        # shoes and gloves
        shoe = s.shoes(); glove, web = s.gloves(); lin, lweb = s.lining()
        black = torso * (1 - wing) * (y > .06); on = shoe["any"]; black = black * (1 - on)
        # stripe down the flanks and legs
        st, tone, edge = s.stripes(); st = st * black
        # eyes
        lens = np.zeros(N); rim = np.zeros(N)
        s.face = s.region(s.hd | (s.lin & (s.S0.fc[:, 1] > 1.03)))
        for e, seed, in_, out in (([(-34, 1056), (-15, 1044), (-8, 1030), (-10, 1017), (-20, 1013), (-31, 1021), (-37, 1040)], (-22, 1034), (-8, 1030), (-34, 1056)),
                                  ([(42, 1051), (25, 1041), (16, 1027), (17, 1014), (28, 1010), (42, 1019), (47, 1034)], (30, 1030), (16, 1027), (42, 1051))):
            m = s.loop([pk(0, *q) for q in e], sig=.0034) * (z > .04); d = s.last[0]; m = np.maximum(m, ss(.0036, .0030, np.hypot(x + .0355, y - 1.049)) * (z > .04)); sd = 1 if seed[0] > 0 else -1
            cx = np.array(seed) / 1000; a = np.degrees(np.arctan2(y - cx[1], (x - cx[0]) * -sd))       # 0 = toward the nose, 90 = up
            wid = np.interp(a, [-180, -90, -40, 0, 30, 60, 90, 130, 165, 180], np.array([1.5, 1.5, 1.8, 2.5, 3.4, 4.8, 6.0, 6.2, 3.6, 1.5]) / 1000)
            face = s.face * (y > .995); rim = np.maximum(rim, ss(wid + .0004, wid - .0004, d) * (1 - m) * face); lens = np.maximum(lens, m * face)
        # ---- compose -------------------------------------------------------------------------------------------
        al = np.tile(WHITE.astype(np.float32), (N, 1)); ro = np.full(N, .50); h = np.zeros(N); em = np.zeros((N, 3), np.float32)
        mix = lambda A, m, c: A + (np.asarray(c, np.float32) - A) * np.asarray(m[:, None] if np.ndim(A) > 1 else m, np.float32)
        hx = s.hexmesh(.0036); bk = BLACK + np.outer(hx, [15, 15, 17]); al = mix(al, black, bk); ro = mix(ro, black, .40 + .16 * (1 - hx)); h += black * (1 - st) * hx * .00010
        sc = WHITE + (MAG - WHITE) * tone[:, None]; sc = mix(sc, edge, PURPLE); al = mix(al, st, sc); ro = mix(ro, st, .48)
        for m, w in ((glove, web), (lin, lweb)):
            al = mix(al, m, PINK); al = mix(al, m * w, WEB); ro = mix(ro, m, .52); h -= m * w * .00018
        em += (lin * (1 - lweb))[:, None] * PINK * .22 + (lin * lweb)[:, None] * WEB * .34
        al = mix(al, rim, RIM); ro = mix(ro, rim, .38); al = mix(al, lens, [250, 251, 254]); ro = mix(ro, lens, .22); em += lens[:, None] * 26
        for k, c, q in (("teal", TEAL, .75), ("white", SOLE, .62), ("sole", RUBBER, .8), ("line", RUBBER, .7)): al = mix(al, shoe[k], c); ro = mix(ro, shoe[k], q)
        for i, u, ln, ax, sg in s.fing:
            v = np.full(S.n, -9.); v[i] = u; q = (v[s.vi] > -1).all(1); t = s.tex(np.maximum(v, 0)); dors = ss(-.2, .5, n @ unit(np.array([sg * 1., 0, .35]) - ax * (np.array([sg * 1., 0, .35]) @ ax)))
            for j, a_ in ((.36, 1.), (.68, .8)):
                for o_ in (-.0011, .0011): h -= q * a_ * .00022 * np.exp(-(((t - j) * ln - o_) / .00055) ** 2) * dors
                h -= q * a_ * .00022 * np.exp(-((t - j) * ln / .0006) ** 2) * (1 - dors)
        s.put(al, ro, h, em, lin)

    def put(s, al, ro, h, em, lin):
        g, m = s.g, s.mask; full = lambda v: g.dilate(np.stack([s.grid(v[:, k]) for k in range(v.shape[1])], -1), m)
        g.set_image("albedo", full(al).clip(0, 255).round()); half = lambda a: a.reshape(RES // 2, 2, RES // 2, 2, 3).mean((1, 3)).clip(0, 255).round(); g.set_image("emissive", half(full(em)))
        o = g.image("orm").astype(float); o = o.repeat(RES // len(o), 0).repeat(RES // o.shape[1], 1); ao = o[..., 0][m] / 255; q = s.newf[s.f]; ao[q] = ao[~q][cKDTree(s.p[~q][::4]).query(s.p[q])[1] * 4]; ao = .35 + .65 * ao; ao = ao + (np.maximum(ao, .8) - ao) * lin
        g.set_image("orm", half(full(np.stack([ao * 255, ro * 255, ro * 0], 1))))
        H = gaussian_filter(full(h[:, None])[..., 0], .5 * RES / 2048) / (.000636 * 2048 / RES); gy, gx = np.gradient(H); nn = unit(np.stack([-gx, gy, np.ones_like(gx)], -1))
        nn = unit(nn.reshape(RES // 2, 2, RES // 2, 2, 3).mean((1, 3))); g.set_image("normal", ((nn * .5 + .5) * 255).round().clip(0, 255))

    def grid(s, v): o = np.zeros(s.mask.shape, np.float32); o[s.mask] = v; return o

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
        spk = {1: [[(735, -138), (680, -136), (640, -128), (610, -124), (590, -130), (575, -150), (556, -176), (530, -180)], [(710, -87), (650, -86), (600, -90), (530, -90)], [(700, -30), (680, -30), (650, -41), (610, -45), (590, -43), (565, -36), (530, -30)],
                   [(705, 18), (680, 19), (640, 15), (600, 12), (565, 20), (530, 21)], [(728, 73), (690, 76), (650, 76), (620, 70), (600, 65), (568, 66), (530, 60)],
                   [(748, 133), (690, 137), (652, 138), (625, 126), (610, 116), (570, 118), (530, 108)], [(745, 177), (690, 174), (650, 174), (620, 168), (590, 158), (560, 153), (530, 152)]],
               -1: [[(728, -120), (700, -118), (640, -110), (600, -110), (580, -122), (565, -146), (550, -166), (524, -172)], [(695, -70), (650, -66), (610, -73), (580, -84), (524, -84)], [(690, -13), (660, -17), (620, -27), (590, -27), (565, -23), (524, -23)],
                    [(695, 30), (650, 30), (600, 29), (570, 37), (524, 37)], [(720, 84), (670, 88), (640, 90), (610, 88), (565, 95), (524, 90)], [(735, 150), (700, 146), (650, 146), (620, 138), (590, 133), (560, 141), (524, 140)],
                    [(735, 195), (690, 191), (645, 190), (610, 183), (590, 177), (550, 170), (524, 168)]]}
        rings = {1: (.698, .666, .638, .611, .583, .556), -1: (.690, .657, .630, .605, .579, .552)}
        for sg in (1, -1):
            A = s.arm(sg); t = np.zeros(s.S.n); t[A["id"]] = 1; ina = (s.tex(t) > .5) & (s.p[:, 1] < .77); P = s.p[ina]; th, r = s.cyl(sg, P); y = P[:, 1]; nr = s.nr[ina]
            sd = np.interp(th, *A["cuff"]) - y                                 # below the cuff groove
            hem = A["hem"] - .0012 * np.ones(len(y)); palm = (P[:, 2] < .004); hem = hem + .005 * ss(.006, -.004, P[:, 2])
            smin = lambda a, b, k: (a + b - np.sqrt((a - b) ** 2 + k * k)) / 2
            C, nn = (np.array(q) for q in CUFF[sg]); d = P - C; ax = next(q[3] for q in s.fing if q[4] == sg and s.S.U[q[0], 2].mean() > .042); rt = np.linalg.norm(d - np.outer(d @ ax, ax), axis=1)
            th_ = smin(d @ unit(nn), .0108 - rt, .002)                         # > 0 on the thumb, below its rolled cuff
            low = smin(np.minimum(sd, y - hem), -th_, .003) + .0002; g = ss(-.0004, .0004, low)
            Y = np.array([np.interp(y, *(np.array(sorted(q), float).T * [[.001], [1]])) for q in spk[sg]]); D = (th - Y + 180) % 360 - 180   # signed angle to each spoke
            r_ = np.maximum(r, .012); ds = np.radians(abs(D)).min(0) * r_
            a = np.where(D >= 0, D, D + 360).min(0); b = np.where(D < 0, -D, 360 - D).min(0); f = a / (a + b + 1e-9); gap = np.radians(a + b) * r_
            bow = .32 * np.clip(gap, .008, .016) * (1 - (2 * f - 1) ** 2); sgm = np.where(D >= 0, D, D + 360).argmin(0); ry = [y - (q - .002 + bow) for q in rings[sg]]; ry[-1] = np.where(sgm < 2, 1, ry[-1]); dr = np.min(np.abs(ry), 0)      # no lowest ring across the thumb
            back = (th > -145) & (th < -35) & (nr[:, 2] < .35); k = abs(y - .581) < .0015; k &= abs(D[1]) < 6; x1 = np.median(P[k, 0]); e = abs(P[:, 0] - x1) / np.sqrt(np.clip(1 - nr[:, 0] ** 2, .05, 1))      # over the thumb pad: straight down to the cuff
            ds = np.where(y < .581, np.where(back, np.minimum(e, ds), ds), ds); near1 = abs(D).argmin(0) == 1; ds = np.where((y < .581) & near1, np.where(back, e, 1), ds)
            k = (y < .563) & (r < .0150) & (th > -148) & (th < 60) & (nr[:, 2] < .3); dr = np.where(k, 1, dr); ds = np.where(k & ~near1, 1, ds)
            ds = np.where((y < rings[sg][-1] - .0010) & (r < (.018 if sg > 0 else .0135)) & ~near1 & (th_ < -.004), 1, ds); ds = np.where((y < .581) & (th > -145) & (th < 10) & (nr[:, 2] < .35), np.minimum(ds, e), ds)      # strands stop where the hand axis runs close to the palm
            line = lambda d, w: ss(w + .0003, w - .0003, d)
            wb = np.maximum.reduce([line(ds, .00065), line(dr, .00065) * (y < np.interp(th, *A["cuff"]) - .003), line(abs(low - .0009), .0009)]); G[ina], W[ina] = g, wb * g
        return G, W

    def lining(s):
        """Hood lining: whole inward-facing region; web = harmonic spokes + scalloped rings at constant distance from the rim."""
        S = s.S; p = s.p; m = s.edge(s.lin, .0011, near=.0014); k = ss(.952, .944, p[:, 1]); m += (s.edge(s.lin, .0045, near=.0038) - m) * k; m *= 1 - ss(1.02, 1.03, p[:, 1]) * ss(-.1, .1, (s.nr * unit(p - np.array([-.001, 1.02, .03], np.float32))).sum(1))
        i = np.nonzero(m > 0)[0]; P = p[i].astype(float); n = unit(np.stack([s.tex(S.blur(S.N[:, k], 4))[i] for k in range(3)], 1)); r = S.U[s.info["rim"]]; r = np.roll(r, -r[:, 1].argmin(), 0); r = r[(r[:, 1] < .950) & (np.arange(len(r)) >= 0)]
        az = np.degrees(np.arctan2(r[:, 0], r[:, 2])); o = np.argsort(az); az, r = az[o], r[o]; q = np.arange(-180, 180, 1.); o = (az > -46) & (az < 34)     # lower rim / floor corner as (radius, height) over azimuth
        A_ = np.r_[-180, -90, -65, az[o], 60, 90, 180]; rb, yb = (gaussian_filter1d(np.interp(q, A_, np.r_[[k[0], k[1], k[2]], v[o], [k[2], k[1], k[0]]]), 6, mode="wrap") for k, v in (((.052, .066, .070), np.hypot(r[:, 0], r[:, 2])), ((.957, .955, .953), r[:, 1])))
        pitch = 15.; R_ = np.maximum(np.hypot(P[:, 0], P[:, 2]), .01); a = np.degrees(np.arctan2(P[:, 0], P[:, 2])); ph = a / pitch + .5; hz, vt = (np.maximum(np.interp(a, np.r_[q, 180], np.r_[v, v[0]]) * k - s_, 0) for v, k, s_ in ((rb, 1, R_), (-yb, 1, -P[:, 1])))
        d = np.hypot(hz, vt); gB = np.stack([-hz * P[:, 0] / R_, vt, -hz * P[:, 2] / R_], 1) / np.maximum(d, 1e-6)[:, None]      # floor: inwards, wall: upwards, so every ring meets every spoke once
        tan = lambda v: np.linalg.norm(v - n * (v * n).sum(1, keepdims=True), axis=1)       # gradient measured along the surface -> constant line width
        gs = tan(np.stack([P[:, 2], 0 * R_, -P[:, 0]], 1) / R_[:, None]); gap = R_ * np.radians(pitch); w = abs(ph - np.round(ph)) * gap / np.maximum(gs, .3)
        fr = ph - np.floor(ph); u = 2 * fr - 1; am = .09 + .11 * ss(.955, .975, P[:, 1]); rg = (d + am * gap * (1 - u * u) - .0105) / .0140; gr = np.maximum(tan(gB), .3) * np.hypot(1, 4 * am * u); rr = np.where((rg > -.4) & ~((hz > vt) & (abs(ph - .5) > 3.5)) & ~((vt > hz) & (rg < .5) & (ph > 2.3) & (ph < 4)), abs(rg - np.round(rg)) * .0140, 1) / gr; w = np.where((rg < 0) & (P[:, 1] < .9575) & (abs(ph - .5) < 3) & (ph < 2.5), 1, w)      # front lapels: spokes run from the first ring to the neck
        wb = np.zeros(len(p)); wb[i] = np.maximum(ss(.0009, .0005, w) * ss(.1, .22, gs), ss(.0009, .0005, rr) * ss(.1, .22, tan(gB))); return m, wb

    def stripes(s):
        S, U = s.S, s.S.U; x, y, z = s.p.T; N = len(x); st, tone, edge = np.zeros(N), np.zeros(N), np.zeros(N); X = np.array([1., 0, 0])
        nx = s.tex(S.blur(S.N[:, 0], 6)); noarm = np.ones(S.n, bool)
        for sg in (1, -1): noarm[s.arm(sg)["id"]] = False
        a, b = S.E.T; q = (U[:, 1] < .555) & (U[:, 1] > .06) & noarm; q[S.W[s.shoeF]] = False; m = q[a] & q[b]; lab = connected_components(sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (S.n, S.n)), False)[1]
        for sg, ref in ((-1, (-.05, .5, .06)), (1, (.045, .5, .06))):
            i = np.nonzero(lab == lab[np.where(q, np.linalg.norm(U - ref, axis=1), 9).argmin()])[0]; P = U[i]; ylo = .095 if sg < 0 else .165
            ys = np.arange(.03 if sg < 0 else .10, .96, .01); C = []; fz = []
            for yy in np.clip(ys, ylo, .87):
                if yy < .545: Q = P[abs(P[:, 1] - yy) < .007]; C.append([(Q[:, 0].min() + Q[:, 0].max()) / 2, yy, (Q[:, 2].min() + Q[:, 2].max()) / 2]); fz.append((yy, Q[:, 2].max(), Q[:, 2].max() - C[-1][2]))
                else:
                    Q = U[(abs(U[:, 1] - yy) < .006) & noarm & (U[:, 0] * sg > 0) & (abs(U[:, 0]) < .1)]; e = Q[Q[:, 0] * sg > np.percentile(Q[:, 0] * sg, 88)]; mid = (Q[:, 2].min() + Q[:, 2].max()) / 2 + .004; C.append([.04 * sg, yy, mid + (np.median(e[:, 2]) - mid) * ss(.72, .79, yy)])
            C = np.array(C); fz = np.array(fz); print("half depth mm", (fz[::3, 2] * 1000).round(), (fz[::3, 0]).round(2))
            if sg > 0:                                                       # bent knee: slices there also cut the calf, so keep the axis a fixed depth behind the kneecap
                k = (fz[:, 0] > .30) & (fz[:, 0] < .46); C[:len(fz)][k, 2] = fz[k, 1] - np.interp(fz[k, 0], [.30, .46], np.interp([.30, .46], fz[:, 0], fz[:, 2])) * (1 - .25 * np.exp(-((fz[k, 0] - .388) / .035) ** 2))
            h = (ys > .545) & (ys < .72); C[h, 2] = np.interp(ys[h], ys[~h], C[~h, 2]); k = ys < ylo; k2 = ys > .87; sl = (C[np.sum(k) + 4] - C[np.sum(k)]) / (ys[4] - ys[0]); C[k] = C[np.sum(k)] + sl * (ys[k] - ylo)[:, None]; C[k2, 1] = ys[k2]
            C = gaussian_filter1d(C, 2.6, axis=0, mode="nearest"); T = unit(np.gradient(C, axis=0)); ip = lambda A, t: np.stack([np.interp(t, np.arange(len(C)), A[:, k]) for k in range(3)], 1)
            t = np.interp(y, ys, np.arange(len(ys)))
            if sg > 0: t = np.where(y < .43, cKDTree(C[:36]).query(s.p)[1].astype(float), t)
            stp = np.linalg.norm(np.gradient(C, axis=0), axis=1)
            for _ in range(4): t = np.clip(t + ((s.p - ip(C, t)) * ip(T, t)).sum(1) / np.interp(t, np.arange(len(C)), stp), 0, len(C) - 1)
            c0, T0 = ip(C, t), ip(T, t); B = unit(np.cross(X, T0)); d = s.p - c0; hi = ss(.43, .52, y); w = (d * B).sum(1) * (1 - hi) + np.arctan2(z - np.interp(y, ys, C[:, 2]), np.maximum(x * sg, .001)) * .08 * hi; t = t * (1 - hi) + np.interp(y, ys, np.arange(len(ys))) * hi; c0 = ip(C, t); w = w - .004 * ss(.2, .5, c0[:, 1]); arc = np.interp(t, np.arange(len(C)), np.cumsum(stp)); lat = d[:, 0] * sg; yc = c0[:, 1]
            leg = np.zeros(S.n); leg[i] = 1; leg = s.tex(leg) > .02; up = (y > .54) & (x * sg > .036)
            hwo = np.interp(yc, [.08, .2, .36, .52, .62, .70, .76, .80, .87], [.0075, .0095, .0125, .019, .021, .017, .012, .010, .011]); hwi = np.interp(yc, [.08, .2, .36, .46, .54], [.006, .008, .0105, .013, .002])
            kn = 1 - .5 * ss(.05, .008, abs(y - .387)) * (w > 0) * (sg > 0) * (y < .46)
            for on, hw in (((leg | up) & (lat > 0), hwo * kn), (leg & (lat < 0) & (y < .553), hwi * kn)):
                v = abs(w) / hw; m = ss(hw + .0005, hw - .0005, abs(w)) * on * np.where(y < .5, ss(0, .06, abs(nx) - .40 + .20 * ss(.07, .03, abs(y - .385)) * (sg > 0)), 1); g = .0042; A_, B_ = arc / g, w / g; k = 9.
                for o in (0, .5): a_, b_ = A_ - o, B_ - o; k = np.minimum(k, np.hypot(a_ - np.round(a_), b_ - np.round(b_)))
                rad = np.interp(v, [0, .18, .8, .95], [.0, .16, .47, .80]); dot = ss(rad + .10, rad - .10, k) * (rad > .02); ed = ss(hw - .0024, hw - .0016, abs(w))
                up_ = m > st; st = np.where(up_, m, st); tone = np.where(up_, dot, tone); edge = np.where(up_, ed, edge)
        return st, tone, edge

    def shoes(s):
        O = {k: np.zeros(len(s.p)) for k in ("any", "teal", "white", "sole", "line")}; s.shoeF = np.zeros(len(s.S.W), bool)
        for k in (0, 1):
            L = shoelabels(s.S0, k, s.RT); dn = np.array([.041, -.987, -.154]) if k == 0 else np.array([-.502, -.215, -.838]); sh = L["roi"] & ~L["leg"]; body = s.edge(sh, .0012); s.shoeF |= sh
            O["any"] = np.maximum(O["any"], body); O["teal"] = np.maximum(O["teal"], body); w = np.maximum.reduce([s.edge(L["side"], .0065, near=.0045), s.edge(L["cap"], .003, near=.004), s.edge(~s.big(~s.big(L["lace"], 4e-5), 2e-5), .0011, near=.0014, local=True)])
            O["white"] = np.maximum(O["white"], w * body); sl = L["side"] & (s.S0.fn @ dn > .8); sl = s.big(sl); sl = ~s.big(~sl); O["sole"] = np.maximum(O["sole"], s.edge(sl, .005, near=.0040, inset=.0016))
        return O


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else None
    if not src:
        src = tempfile.mktemp(suffix=".glb"); Path(src).write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show", BASE]))
    P = Painter(src); P.geometry(); P.rechart(); P.paint(); P.g.save(sys.argv[2] if len(sys.argv) > 2 else ROOT / "models/spider-gwen.glb")
