#!/usr/bin/env python3
"""In-place refinement of models/spiderman_noir.glb: straighten ragged creases, rebuild all textures from sculpt-derived regions.
Triangles and UVs are untouched; hard creases get their own vertex normals.   python3 pipeline/chars/spiderman_noir/refine.py [input.glb] [output.glb]
Default input is the committed GLB (git show bb14404:models/spiderman_noir.glb). Units are metres; picks are (view az, x mm, y mm[, elev])."""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "pipeline"))
from glbio import GLB, unit

BASE = "bb14404:models/spiderman_noir.glb"
RES = 4096          # albedo atlas; normal/ORM/emissive are stored at half size
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


# ---- geometry ----------------------------------------------------------------------------------------------------
def fnv(U,W):
    t=U[W];fn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);A=np.linalg.norm(fn,axis=1)/2;fn=unit(fn)
    N=np.zeros((len(U),3));e=[unit(t[:,(k+1)%3]-t[:,k]) for k in range(3)]
    for k in range(3):np.add.at(N,W[:,k],fn*np.arccos(np.clip((e[k]*-e[k-1]).sum(1),-1,1))[:,None])
    return fn,A,unit(N)
def edges(W):
    e=np.sort(np.vstack([W[:,[0,1]],W[:,[1,2]],W[:,[2,0]]]),1);f=np.tile(np.arange(len(W)),3);o=np.lexsort((e[:,1],e[:,0]));e,f=e[o],f[o];return e[::2],f[::2],f[1::2]


def snap(U,W,it=4,sl=.006,sr=.0012,R=.014,thr=.55,sel=None):
    """Straighten ragged creases: slide crease vertices onto the local mean of the crease line (length-weighted), across the line only."""
    U=U.copy();E,fa,fb=edges(W)
    for q in range(it):
        fn,A,N=fnv(U,W);d=np.arccos(np.clip((fn[fa]*fn[fb]).sum(1),-1,1));L=np.linalg.norm(U[E[:,0]]-U[E[:,1]],axis=1)
        sg=np.sign(((U[W[fb]].mean(1)-U[W[fa]].mean(1))*fn[fa]).sum(1)); new=np.zeros_like(U);tot=np.zeros(len(U))
        for s0 in(1,-1):
            cr=(d>thr)&(sg==s0);n=np.maximum((L[cr]/.001).astype(int),1);i=np.repeat(np.nonzero(cr)[0],n);t=np.random.default_rng(q).random(len(i))[:,None]
            C=U[E[i,0]]*(1-t)+U[E[i,1]]*t;cw=np.minimum(d[i],1.4)*L[i]/np.repeat(n,n);v=np.unique(E[cr])
            if sel is not None:v=v[sel(U[v])]
            nb=cKDTree(C).query_ball_point(U[v],R);cnt=np.array([len(b)for b in nb]);j=np.concatenate(nb).astype(int);o=np.repeat(np.arange(len(v)),cnt);X=C[j]-U[v][o];r=np.linalg.norm(X,axis=1);b=lambda w:np.bincount(o,w,len(v))
            w=cw[j]*np.exp(-(r/.007)**2)
            for _ in range(2):
                S0=b(w)+1e-15;m=np.stack([b(w*X[:,c])for c in range(3)],1)/S0[:,None];Y=X-m[o];S=np.stack([np.stack([b(w*Y[:,a]*Y[:,c])for c in range(3)],1)for a in range(3)],1)/S0[:,None,None]
                ev,ec=np.linalg.eigh(S);T=ec[:,:,2];lin=1-np.sqrt(np.maximum(ev[:,1],0)/(ev[:,2]+1e-12));s=(X*T[o]).sum(1);pr=X-s[:,None]*T[o];w=cw[j]*np.exp(-(r/.008)**2-(pr**2).sum(1)/2/.0025**2)
            w=cw[j]*np.exp(-s**2/2/sl**2-(pr**2).sum(1)/2/sr**2);S0=b(w)+1e-15;mv=np.stack([b(w*pr[:,c])for c in range(3)],1)/S0[:,None];tip=abs(b(w*s)/S0)
            k=ss(.4,.7,lin)*ss(.0035,.0015,tip);new[v]+=mv*k[:,None];tot[v]+=1
        mv=new/np.maximum(tot,1)[:,None];U+=mv;print(q,int((tot>0).sum()),(np.linalg.norm(mv,axis=1).max()*1000).round(2),flush=True)
    return U
def split_normals(U,W,thr=.7,it=2):
    """Auto-smooth corner normals (Fx3x3): creases above thr stay hard, slivers carry no weight."""
    E,fa,fb=edges(W);fn,A,_=fnv(U,W);nf=len(W);t=U[W];e=[unit(t[:,(k+1)%3]-t[:,k])for k in range(3)]
    d=np.arccos(np.clip((fn[fa]*fn[fb]).sum(1),-1,1));q=d<(thr if np.isscalar(thr) else np.maximum(thr[fa],thr[fb]));I=[];J=[]
    for v in(0,1):
        vv=E[q,v];c=lambda f:f*3+(W[f]==vv[:,None]).argmax(1);I.append(c(fa[q]));J.append(c(fb[q]))
    I,J=np.concatenate(I),np.concatenate(J);G=connected_components(sp.coo_matrix((np.ones(len(I)),(I,J)),(nf*3,nf*3)),False)[1];ng=G.max()+1;N=np.zeros((ng,3))
    for k in range(3):
        a=np.arccos(np.clip((e[k]*-e[k-1]).sum(1),-1,1));np.add.at(N,G[np.arange(nf)*3+k],fn*(a*np.minimum(A,2e-5))[:,None])
    N=unit(N);GF=G.reshape(-1,3);a=np.concatenate([GF[:,k]for k in range(3)]);b=np.concatenate([GF[:,(k+1)%3]for k in range(3)]);l=np.linalg.norm(U[W.T.ravel()]-U[W[:,[1,2,0]].T.ravel()],axis=1)
    for _ in range(it):
        w=np.exp(-(l/.004)**2)*np.exp(-(1-(N[a]*N[b]).sum(1))/.06)*.5;M=N.copy()
        for c in range(3):M[:,c]+=np.bincount(a,w*N[b,c],ng)+np.bincount(b,w*N[a,c],ng)
        N=unit(M)
    return N[GF]

AX=np.array([-.05728884,.93904454,.33898869]);AX/=np.linalg.norm(AX);HO=np.array([.0005775,1.0747944,.0133464])
def hat(p):
    q=p-HO;h=q@AX;q=q-h[:,None]*AX;ex=np.cross([0,0,1.],AX);ex/=np.linalg.norm(ex);ez=np.cross(AX,ex);return h,np.hypot(q@ex/.050,q@ez/.056),np.degrees(np.arctan2(q@ex,q@ez))
def geometry(U,W,U0=None):
    U0=U.copy()
    def lim(U):d=U-U0;m=np.linalg.norm(d,axis=1,keepdims=True);return U0+d*np.minimum(1,.004/np.maximum(m,1e-9))
    band=lambda p:(lambda h,r,t:(h>-.068)&(h<-.012)&(r<1.5)&(p[:,1]>.99))(*hat(p))
    U=snap(U,W,6,sel=band)
    lens=lambda p:(p[:,2]>-.02)&(p[:,1]>.957)&(p[:,1]<1.02)&(np.hypot(p[:,0],p[:,2]-.02)<.062)&(hat(p)[0]<-.055)
    U=snap(U,W,5,sl=.004,sel=lens)
    hem=lambda p:(p[:,1]<.20)&(p[:,1]>.143)
    U=snap(U,W,5,sl=.009,sr=.0014,R=.018,sel=hem)
    cuff=lambda p:(abs(p[:,0])>.112)&(p[:,1]<.612)&(p[:,1]>np.where(p[:,0]<0,.534-.4*(p[:,0]+.2)-.02*(p[:,2]<0),.520-.02*(p[:,2]<.06)))
    U=snap(U,W,4,sl=.006,sel=cuff)
    belt=lambda p:(p[:,1]<.660)&(p[:,1]>.612)&(p[:,2]>.03)&(p[:,0]>-.060)&(p[:,0]<.024)
    U=snap(U,W,4,sl=.008,sel=belt)
    coat=lambda p:(p[:,1]<.935)&(p[:,1]>.80)&(np.hypot(p[:,0]+.003,p[:,2]-.03)>.046)
    U=snap(U,W,4,sl=.004,sr=.0014,sel=lambda p:(p[:,1]<.662)&(p[:,1]>.612)&(p[:,2]>.03)&(p[:,0]>-.092)&(p[:,0]<-.058))
    U=snap(U,W,3,sl=.006,sel=coat)
    sole=lambda p:(p[:,1]<.027)
    U=snap(U,W,4,sl=.008,sr=.0016,R=.018,sel=sole)
    U=lim(U)
    # buckle plate: iron out the dimples, keep the outline
    E=edges(W)[0];a,b=E.T;l=np.linalg.norm(U[a]-U[b],axis=1);n=len(U);bk=(U[:,0]>-.083)&(U[:,0]<-.066)&(U[:,1]>.6235)&(U[:,1]<.6495)&(U[:,2]>.036)&(fnv(U,W)[2][:,2]>.6)
    w=1/np.maximum(l,3e-4);A=sp.coo_matrix((np.r_[w,w],(np.r_[a,b],np.r_[b,a])),(n,n)).tocsr();L=sp.diags(1/np.asarray(A.sum(1)).ravel())@A
    for _ in range(60):U[bk]=(L@U)[bk]
    U[:,1]-=U[:,1].min();return U
def thresholds(c):
    """Per-face hard-edge angle: cloth folds, hands, brim rim and crown stay smooth."""
    h,r,_=hat(c);t=np.full(len(c),.7);x,y,z=c.T
    t[(h>-.075)&(y>.97)&((r>1.52)&(h<-.02)|(h>-.018))]=9;t[(y<.36)&(y>.045)]=9;t[(y<.20)&(y>.143)]=.7
    t[(y<.545)&(y>.44)&(abs(x)>.13)&(np.where(x<0,.534-.4*(x+.2),.527)>y)]=1.3
    t[(y<=.05)&(y>.026)]=9;t[(abs(x)>.13)&(y<.535)&(y>.44)&(np.where(x<0,.53-.4*(x+.2),.522)>y)]=9
    t[(np.hypot(x+.003,z-.03)<.052)&(y>.88)&(h<-.07)&~((z>.05)&(y>.958))]=9
    t[(y<.86)&(y>.61)&(abs(x)>.12)]=9
    return t

# ---- regions: crease-walled watershed over faces ----------------------------------------------------------------
class Seg:
    def __init__(s,U,W):
        s.U,s.W=U,W;E,a,b=edges(W);s.fe,s.a,s.b=E,a,b;s.fn,s.A,_=fnv(U,W);s.fc=U[W].mean(1);d=s.fc[b]-s.fc[a];s.l=np.linalg.norm(d,axis=1)+1e-9
        ang=np.arccos(np.clip((s.fn[a]*s.fn[b]).sum(1),-1,1));x=np.maximum(ang-s.l/.008,0);conc=(d*s.fn[a]).sum(1)>0;s.cv,s.cx=x*conc,x*~conc
    def hit(s,az,x,y,el=0,clip=None):
        A,e=np.radians(az),np.radians(el);r,f=np.array([np.cos(A),0,-np.sin(A)]),np.array([np.sin(A)*np.cos(e),np.sin(e),np.cos(A)*np.cos(e)]);q=np.array([0,y/1000,0]);P=np.stack([s.U@r,(s.U-q)@np.cross(f,r)],1)[s.W]-[x/1000,0]
        c=lambda a,b:a[:,0]*b[:,1]-a[:,1]*b[:,0];q=(c(P[:,0],P[:,1])>=0)&(c(P[:,1],P[:,2])>=0)&(c(P[:,2],P[:,0])>=0)&(s.fn@f>0)
        if clip is not None:q&=clip(s.fc)
        k=np.nonzero(q)[0]
        if not len(k):print("MISS",az,x,y);return None
        return k[np.argmax(s.fc[k]@f)]
    def grow(s,seeds,convex=1.,ok=None,k=1.):
        w=.02*s.l+.02*k*s.cv+.02*convex*s.cx;n=len(s.W)
        if ok is not None:w=w+~(ok[s.a]&ok[s.b])*1.
        G=sp.coo_matrix((np.r_[w,w],(np.r_[s.a,s.b],np.r_[s.b,s.a])),(n,n)).tocsr();return np.stack([dijkstra(G,indices=np.asarray(q),min_only=True)for q in seeds]).argmin(0)
SEEDS=dict(
 hat=[(0,0,1090),(0,0,1050),(0,0,990),(90,-20,1080),(180,0,1090),(270,20,1080),(90,-85,985),(270,85,985),(0,-75,1020),(0,75,1040)],
 head=[(0,0,950),(0,-30,945),(0,20,920),(0,-7,973),(0,-28,952),(0,25,950),(0,-7,985,-25),(50,5,1005,-25),(60,5,1005,-25),(70,5,1008,-25),(80,0,1010,-25),(90,0,1015,-25),(60,-10,992),(60,0,1005),(60,10,1010),(270,30,960),(90,-20,1010),(270,0,990)],
 vest=[(0,0,850),(0,-50,800),(0,0,700),(0,-20,888),(0,-55,700),(0,10,670)],
 belt=[(0,0,636),(0,-50,636),(0,15,636)],
 buckle=[(0,-74,636),(0,-80,628),(0,-68,645)],
 legs=[(0,-122,21),(0,-114,22),(270,-36,20),(270,-60,26),(330,-120,300),(330,-115,280),(330,-125,270),(330,-122,320),(0,-30,600),(0,10,560),(0,-80,400),(0,-100,200),(0,-110,60),(0,120,60),(180,120,60),(180,-110,60),(0,35,440),(270,45,490),(0,12,490),(270,84,430),(270,84,370),(0,60,300),(0,80,230),(180,115,140),(180,-105,140),(0,-55,540),(0,-130,25),(0,130,25),(180,105,28),(180,-135,28),(0,-160,25),(0,130,32)],
 coat=[(0,70,700),(0,60,500),(0,150,250),(0,-100,700),(0,-140,400),(0,-200,200),(180,0,700),(180,0,400),(180,60,300),(180,-100,300),(180,0,900),(90,0,400),(270,0,400),(90,-60,450),(90,-50,330),(90,-70,250),(90,-48,430),(90,-50,560),(30,72,600),(90,-45,500),(90,-37,500),(90,-37,550),(90,-37,470),(90,-10,640),(0,110,890),(0,-105,780),(0,-105,700),(0,-107,640),(320,-70,760),(320,-80,840),(0,92,740),(0,95,680),(0,90,620),(90,20,900),(180,-110,890),(180,-125,893),(180,-112,875),(180,-118,878),(180,-120,868),(180,60,870),(180,-90,870),(180,60,800),(180,-60,800),(0,80,800),(270,-20,860),(180,90,760),(180,-90,760),(90,0,180),(180,140,250),(180,-160,250)],
 lining=[(330,28,340),(330,28,400),(330,28,300),(330,32,415),(0,64,290),(0,62,297),(0,65,280),(0,-10,300),(0,20,200),(0,-20,400),(0,10,350),(0,50,190),(0,-155,200),(0,48,330),(0,55,250),(0,57,300),(0,60,285),(0,64,262),(0,68,232),(0,66,212),(0,-82,750),(0,-80,700),(330,-50,700),(30,-95,760),(0,-82,590),(0,-102,480),(0,-118,420)],
 collar=[(270,20,853),(270,36,833),(270,7,865),(0,-110,960),(0,-120,880),(0,80,980),(0,60,870),(180,-105,985),(180,-110,970),(270,-38,970),(270,-38,1000),(0,88,1005),(180,-96,990),(180,-93,1000),(180,-95,980),(60,20,1008),(180,0,980),(180,60,980),(180,-60,980),(90,0,960),(270,-60,960),(0,-80,900),(0,45,880),(0,90,985),(0,-155,874),(0,-165,872),(40,52,1000),(40,60,1020),(60,25,1013),(40,35,975),(40,45,995),(90,-40,1008),(90,-60,995),(90,-60,970),(90,-75,940),(90,-70,932),(320,-90,1000)],
 lens=[(0,-28,972),(0,25,972),(270,50,980),(90,-50,985),(0,-28,985,-25),(0,25,985,-25)],
 sole=[(270,-36,9),(270,-12,10),(270,-45,10),(270,0,12),(270,-60,10),(270,-85,10),(0,-150,8),(0,-100,9),(0,-130,6),(0,120,10),(0,135,8),(180,105,8),(180,-135,8),(0,-190,10),(270,85,6),(270,110,7),(270,70,5),(90,15,8),(90,35,8),(90,-100,8),(90,-60,10)],
 sleeve=[(0,170,700),(0,-180,585),(0,190,585),(0,-180,555),(0,190,555),(180,180,555),(180,-180,555),(90,-60,860),(90,-60,800),(90,-90,700),(0,170,650),(0,-160,650),(180,170,650),(180,-160,650),(270,-60,800),(270,-80,700),(0,140,840),(0,-135,820),(180,-150,840),(180,105,785),(180,120,795),(180,105,760),(180,98,800),(180,140,840),(0,140,870),(180,-138,870),(180,120,870)],
 glove=[(0,-180,500),(0,190,500),(180,190,490),(180,-180,490),(90,-40,490),(270,40,490)])


# ---- halftone lattice: near-isometric flattening of each cloth panel --------------------------------------------
def flatten(U, W, faces, init, cut=None, it=300, spread=0):
    """ARAP parameterisation (metres) of a face set. init(points)->uv; cut(face centroids)->angle, edges jumping >180 deg are opened."""
    w = W[faces]; n = len(w); E, fa, fb = edges(w); ok = np.ones(len(E), bool)
    e = np.sort(np.vstack([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), 1); f = np.tile(np.arange(n), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, f = e[o], f[o]
    s = (e[1:] == e[:-1]).all(1); i = np.nonzero(s)[0]; E, fa, fb = e[i], f[i], f[i + 1]; c = U[w].mean(1)
    if cut is not None: a = cut(c); keep = abs(a[fa] - a[fb]) < 180; E, fa, fb = E[keep], fa[keep], fb[keep]
    I, J = [], []
    for v in (0, 1):
        q = lambda f: f * 3 + (w[f] == E[:, v][:, None]).argmax(1); I.append(q(fa)); J.append(q(fb))
    I, J = np.concatenate(I), np.concatenate(J); m, G = connected_components(sp.coo_matrix((np.ones(len(I)), (I, J)), (n * 3, n * 3)), False); G = G.reshape(-1, 3)
    P = U[w]; a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]; ex = unit(a); fn = unit(np.cross(a, b)); ey = np.cross(fn, ex)
    X = np.stack([np.zeros((n, 2)), np.stack([(a * ex).sum(1), 0 * a[:, 0]], 1), np.stack([(b * ex).sum(1), (b * ey).sum(1)], 1)], 1)
    x0 = np.zeros((m, 2)); cnt = np.zeros(m); iv = init(P.reshape(-1, 3), np.repeat(c, 3, 0)).reshape(n, 3, 2)
    for k in range(3): np.add.at(x0, G[:, k], iv[:, k]); np.add.at(cnt, G[:, k], 1)
    x = x0 / cnt[:, None]; C = []
    for k in range(3):                                                       # cotangent of the corner opposite edge (k, k+1)
        p, q = X[:, k] - X[:, (k + 2) % 3], X[:, (k + 1) % 3] - X[:, (k + 2) % 3]; C.append(np.clip((p * q).sum(1) / np.maximum(abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]), 1e-12), .02, 20))
    i = np.concatenate([G[:, k] for k in range(3)]); j = np.concatenate([G[:, (k + 1) % 3] for k in range(3)]); cw = np.concatenate(C)
    A = sp.coo_matrix((np.r_[cw, cw], (np.r_[i, j], np.r_[j, i])), (m, m)).tocsr(); L = sp.diags(np.asarray(A.sum(1)).ravel() + 1e-6) - A; lu = splu(L.tocsc())
    dr = lambda f: (lambda q: q[:, 0] + 1j * q[:, 1])(X[f, (w[f] == E[:, 1][:, None]).argmax(1)] - X[f, (w[f] == E[:, 0][:, None]).argmax(1)])      # shared edge in each face's own frame
    tr = dr(fb) * dr(fa).conj(); tr /= np.maximum(abs(tr), 1e-20)            # carries a rotation from face b's frame to face a's
    D = np.concatenate([X[:, k] - X[:, (k + 1) % 3] for k in range(3)]); f3 = np.tile(np.arange(n), 3)
    for _ in range(it):
        d = x[i] - x[j]; S = np.zeros((n, 2, 2)); np.add.at(S, f3, cw[:, None, None] * d[:, :, None] * D[:, None, :])
        t = np.arctan2(S[:, 1, 0] - S[:, 0, 1], S[:, 0, 0] + S[:, 1, 1])
        if spread:                                                            # share rotations with neighbours: distortion spreads instead of pinching into a swirl
            z = np.exp(1j * t)
            for _k in range(spread): z = z + sum(np.bincount(u_, q_.real, n) + 1j * np.bincount(u_, q_.imag, n) for u_, q_ in ((fa, z[fb] * tr), (fb, z[fa] * tr.conj()))); z /= np.maximum(abs(z), 1e-9)
            t = np.angle(z)
        co, si = np.cos(t)[f3], np.sin(t)[f3]
        r = np.stack([co * D[:, 0] - si * D[:, 1], si * D[:, 0] + co * D[:, 1]], 1) * cw[:, None]; b_ = np.zeros((m, 2)); np.add.at(b_, i, r); np.add.at(b_, j, -r); x = lu.solve(b_ + 1e-6 * x)
    uv = x[G]; J_ = np.stack([uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]], -1) @ np.linalg.inv(np.stack([X[:, 1], X[:, 2]], -1) + 1e-12 * np.eye(2)); ar = np.linalg.norm(np.cross(a, b), axis=1); sv = np.linalg.svd(J_, compute_uv=False); o = np.argsort(sv[:, 0])
    cs = np.cumsum(ar[o]) / ar.sum(); print("  panel", n, "stretch p5/p95", sv[o, 0][np.searchsorted(cs, .95)].round(2), np.sort(sv[:, 1])[int(.05 * n)].round(2), "flips", round(float(ar[np.linalg.det(J_) < 0].sum() / ar.sum()), 4))
    up = (J_ @ np.stack([(ex[:, 1]), (ey[:, 1])], 1)[:, :, None])[:, :, 0] * ar[:, None]; up = up.sum(0); th = np.pi / 2 - np.arctan2(up[1], up[0])   # vertical garment direction -> +v
    return uv @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])


def tube(P, sel, ys, h):
    """Slice centres of a roughly vertical tube."""
    c = np.array([[(q.min() + q.max()) / 2 for q in P[sel & (abs(P[:, 1] - y) < h)][:, [0, 2]].T] for y in ys]); return gaussian_filter1d(c, 1.5, axis=0, mode="nearest")


# ---- paint -------------------------------------------------------------------------------------------------------
class Painter:
    def __init__(s, src):
        g = s.g = GLB(src); s.W = g.weld[g.F]; s.U = geometry(g.U.astype(float), s.W); g.set_positions(s.U)
        s.C = s.U[s.W].mean(1); s.regions(); s.fair(); g.set_positions(s.U); s.S = Seg(s.U, s.W); s.C = s.S.fc
        s.cn = split_normals(s.U, s.W, thresholds(s.C)); n = len(s.U); m = s.is_("legs") & (s.C[:, 1] < .075); vn = np.zeros((n, 3)); np.add.at(vn, s.W[m].ravel(), s.cn[m].reshape(-1, 3)); on = np.bincount(s.W[m].ravel(), minlength=n) > 0
        E = s.S.fe[on[s.S.fe].all(1)]; A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); vn = unit(vn); v0 = vn.copy()
        for _ in range(8): vn = unit(.5 * vn + .5 * unit(A @ vn))            # calm leather: no leftover relief in the shading
        k = np.clip((.070 - s.U[:, 1]) / .015, 0, 1)[:, None]; vn = unit(vn * k + v0 * (1 - k)); s.cn[m] = vn[s.W[m]]; s.unweld()

    def fair(s, pairs=("band hat", "band head", "belt vest", "belt legs", "belt lining", "vest lining", "coat lining", "sleeve lining", "legs lining", "legs sole", "vest head", "coat collar", "vest collar")):
        """Draw every material boundary as a fair curve (max 3 mm), carry the surrounding surface along, then iron band, belt and buckle."""
        U0 = s.U.copy(); U = s.U; n = len(U); E = s.S.fe; bd = np.zeros(len(E), bool)
        for q in pairs: bd |= s.border(*q.split())
        e = E[bd]; deg = np.bincount(e.ravel(), minlength=n); on = deg == 2; B = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); B = sp.diags(1 / np.maximum(deg, 1)) @ B
        for _ in range(140):                                                 # Taubin: removes the teeth without shrinking the curve
            for k in (.5, -.52): U = U + k * on[:, None] * (B @ U - U)
        so = s.is_("sole"); rows = [(s.border("legs", "sole"), 0), ((s.S.cx > .45) & so[s.S.a] & so[s.S.b] & (np.maximum(s.S.fn[s.S.a, 1], s.S.fn[s.S.b, 1]) > .5), 1)]; q = np.zeros(n, bool)      # welt: sole edges follow one smooth height curve along each foot
        for sg in (-1, 1):
            v = np.unique(s.W[so]); v = v[U0[v, 0] * sg > 0]; m = U0[v][:, [0, 2]].mean(0); ax = np.linalg.svd(U0[v][:, [0, 2]] - m, full_matrices=False)[2][0]
            for w, k in rows:
                e_ = E[w]; e_ = e_[U0[e_[:, 0], 0] * sg > 0]; vv = np.unique(e_); vv = vv[~q[vv]]; P_ = s.edge(w); P_ = P_[P_[:, 0] * sg > 0][::3]; a = (P_[:, [0, 2]] - m) @ ax; b = (U0[vv][:, [0, 2]] - m) @ ax; ok = np.ones(len(a), bool)
                for _ in range(4): K = np.exp(-((b[:, None] - a[None, ok]) / .010) ** 2 / 2) + 1e-12; X_ = a[None, ok] - b[:, None]; S0, S1, S2 = K.sum(1), (K * X_).sum(1), (K * X_ * X_).sum(1); fit = ((S2[:, None] - S1[:, None] * X_) * K @ P_[ok, 1]) / np.maximum(S0 * S2 - S1 ** 2, 1e-20); o = np.argsort(b); r_ = abs(P_[:, 1] - np.interp(a, b[o], fit[o])); ok = r_ < max(.0015, 1.5 * np.median(r_))
                near = abs(U0[vv, 1] - fit) < .006; vv, fit = vv[near], fit[near]; U[vv, 1] = fit; q[vv] = True
        cap = np.where(q, .006, .003)[:, None]
        d = U - U0; m = np.linalg.norm(d, axis=1, keepdims=True); d *= np.minimum(1, cap / np.maximum(m, 1e-9)); fix = (deg > 0) | q
        A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); A = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A; D = d.copy()
        for _ in range(25): D = np.where(fix[:, None], d, .93 * (A @ D))
        U = U0 + D
        for name, it in (("band", 40), ("belt", 30)):
            v = np.zeros(n, bool); v[s.W[s.is_(name)].ravel()] = True; o = np.zeros(n, bool); o[s.W[~s.is_(name)].ravel()] = True; v &= ~o
            for _ in range(it): U[v] = (A @ U)[v]
        v = np.unique(s.W[s.is_("buckle") & (s.S.fn[:, 2] > -.3)]); y = U[v, 1]; hi, lo = np.percentile(y, 93), np.percentile(y, 7)      # square the buckle: level its top and bottom edges
        U[v, 1] = np.where(y > hi - .002, hi + .15 * (y - hi), np.where(y < lo + .002, lo + .15 * (y - lo), y))
        lg = np.zeros(n, bool); lg[s.W[s.is_("legs")].ravel()] = True; o = np.zeros(n, bool); o[s.W[~s.is_("legs")].ravel()] = True; v = lg & ~o & (U[:, 1] > .020) & (U[:, 1] < .060); c = U0[E].mean(1); m = s.is_("legs"); q = (s.S.cv + s.S.cx > .3) & m[s.S.a] & m[s.S.b] & (c[:, 1] > .023) & (c[:, 1] < .052); v &= cKDTree(s.edge(q)).query(U0)[0] < .009; s.vamp = [s.vamp_plane(sg) for sg in (-1, 1)]
        for _ in range(400): U[v] = (A @ U)[v]
        free_ = v[s.W].any(1)                                               # the undercut step has to unfold, so it may turn past its old normal
        f0, a0, _ = fnv(U0, s.W); k = np.ones(n)                             # back off wherever a triangle would flip or collapse
        for _ in range(40):
            f1, a1, _ = fnv(U0 + k[:, None] * (U - U0), s.W); bad = ((f1 * f0).sum(1) < .1) & (a0 > 1e-8) & ~free_ | (a1 < np.where(free_, 1e-10, np.minimum(.15 * a0, 2e-8))); bad &= (k[s.W] > 0).any(1)
            if not bad.any(): break
            k[np.unique(s.W[bad])] *= .6; k[k < .05] = 0
        U = U0 + k[:, None] * (U - U0); print("guarded", int((k < 1).sum()), "left", int(bad.sum()))
        U[:, 1] -= U[:, 1].min(); s.U = U; print("fair", len(e), "edges, max mm", (np.linalg.norm(U - U0, axis=1).max() * 1000).round(2))

    def vamp_plane(s, sg):
        """Plane through the longest vamp crease of one boot (RANSAC), so its seam can be drawn unbroken."""
        m = s.is_("legs"); c = s.U[s.S.fe].mean(1); q = (s.S.cv + s.S.cx > .45) & m[s.S.a] & m[s.S.b] & (c[:, 1] > .024) & (c[:, 1] < .052) & (c[:, 0] * sg > 0); P = s.edge(q)[::4]; r = np.random.default_rng(1); best = (0, None)
        for _ in range(1500):
            a, b, c_ = P[r.integers(0, len(P), 3)]; nn = np.cross(b - a, c_ - a); L = np.linalg.norm(nn)
            if L < 1e-7 or abs(nn[1] / L) > .85: continue
            k = (abs((P - a) @ (nn / L)) < .0012).sum()
            if k > best[0]: best = (k, (nn / L, a))
        nn, a = best[1]; print("vamp", sg, best[0], len(P), nn.round(2), a.round(3)); return nn, a

    def unweld(s):
        """Give hard creases their own vertex normals. Triangles, positions and UVs are unchanged; only attribute vertices are duplicated."""
        g = s.g; c = g.F.ravel(); q = np.round(s.cn.reshape(-1, 3), 3); _, i, inv = np.unique(np.column_stack([c, q]), axis=0, return_index=True, return_inverse=True); v = c[i]; j = g.j
        g.P, g.UV, g.T, g.weld = g.P[v], g.UV[v], g.T[v], g.weld[v]; g.N = s.cn.reshape(-1, 3)[i].astype(np.float32); g.F = inv.reshape(-1, 3).astype(np.int64); at = g.prim["attributes"]
        g.tangents()
        def put(k, x, ct): a = j["accessors"][k]; a["componentType"], a["count"] = ct, len(x); a.pop("byteOffset", None); a.pop("min", None); a.pop("max", None); g.views[a["bufferView"]] = bytearray(x.tobytes()); j["bufferViews"][a["bufferView"]].pop("byteStride", None)
        assert len({j["accessors"][k]["bufferView"] for k in [*at.values(), g.prim["indices"]]}) == len(at) + 1
        for k, x in (("POSITION", g.P), ("NORMAL", g.N), ("TEXCOORD_0", g.UV), ("TANGENT", g.T)): put(at[k], x.astype(np.float32), 5126)
        put(g.prim["indices"], g.F.ravel().astype(np.uint32)[:, None], 5125); print("vertices", len(v))

    def regions(s):
        S = s.S = Seg(s.U, s.W); seeds = {k: [i for i in (S.hit(*q) for q in v) if i is not None] for k, v in SEEDS.items()}
        seeds["head"] = [i for i in seeds["head"] if np.hypot(s.C[i, 0] + .003, s.C[i, 2] - .02) < .068]      # rays stopped by the collar are not head seeds
        h, r, t = hat(s.C); n = S.fn @ AX; near = lambda th, hh, rr, q: [int(np.argmin(np.where(q, ((t - a + 180) % 360 - 180) ** 2 / 9 + ((h - hh) / .002) ** 2 + ((r - rr) / .04) ** 2, 1e9))) for a in th]; ring = np.arange(-180, 180, 12)
        seeds["band"] = near(ring, -.043, 1.12, abs(n) < .5); seeds["hat"] += near(ring, -.012, 1.0, abs(n) < .5) + near(ring, -.045, 1.6, (n > .5) & ((abs(t) < 100) | (h > -.056))); seeds["head"] += near(ring[abs(ring) > 80], -.074, .92, abs(n) < .5)
        names = list(seeds); L = S.grow([seeds[k] for k in names]); s.names = names; ix = names.index
        L[L == ix("lens")] = ix("head"); y = s.C[:, 1]                       # lenses are painted from their own outline
        L[(L == ix("glove")) & (s.C[:, 0] < .150) & (s.C[:, 0] > -.140)] = ix("coat"); q = np.isin(L, [ix("coat"), ix("sleeve")]) & (y < .72); m = q[S.a] & q[S.b]
        lab = connected_components(sp.coo_matrix((np.ones(m.sum()), (S.a[m], S.b[m])), (len(L),) * 2), False)[1]; arm = np.isin(lab, lab[[S.hit(0, 165, 690), S.hit(0, -160, 660)]]) & q
        L[q & ~arm] = ix("coat"); L[arm] = ix("sleeve")
        up = np.isin(L, [ix("coat"), ix("sleeve")]) & (y >= .72); g2 = S.grow([seeds["coat"] + list(np.nonzero((L == ix("coat")) & (y < .72))[0]), seeds["sleeve"] + list(np.nonzero((L == ix("sleeve")) & (y < .72))[0])], ok=up | (q & (y > .70))); L[up] = np.where(g2 == 0, ix("coat"), ix("sleeve"))[up]
        for sg in (1, -1):                                                   # the inside of the sleeves is lining
            a = (L == ix("sleeve")) & (s.C[:, 0] * sg > 0); yy = np.arange(.53, .86, .015); c = tube(s.C, a, yy, .012); rv = unit(np.stack([s.C[:, 0] - np.interp(y, yy, c[:, 0]), 0 * y, s.C[:, 2] - np.interp(y, yy, c[:, 1])], 1)); inn = a & ((rv * S.fn).sum(1) < -.35) & (y < .60)
            L[inn] = ix("lining")
        rx, rz = s.C[:, 0] + .02, s.C[:, 2] + .01; q = (L == ix("coat")) & (y < .62) & ((rx * S.fn[:, 0] + rz * S.fn[:, 2]) / np.hypot(rx, rz) < -.65); L[q] = ix("lining")
        for _ in range(3):                                                   # small islands take the label of their surroundings
            m = L[S.a] == L[S.b]; k, lab = connected_components(sp.coo_matrix((np.ones(m.sum()), (S.a[m], S.b[m])), (len(L),) * 2), False); ar = np.bincount(lab, S.A); small = ar[lab] < 6e-4
            for a_, b_ in ((S.a, S.b), (S.b, S.a)):
                e = small[a_] & ~small[b_]; v = np.zeros((k, len(names))); np.add.at(v, (lab[a_[e]], L[b_[e]]), S.l[e]); got = small & (v.max(1) > 0)[lab]; L[got] = v.argmax(1)[lab][got]; small &= ~got
        q = np.nonzero((L == ix("coat")) & (y > .32) & (y < .485) & (s.C[:, 0] < -.085) & (s.C[:, 0] > np.interp(y, [.33, .377, .395, .42, .44, .46, .485], [-.1435, -.1355, -.1325, -.1285, -.1255, -.1215, -.1165])) & (s.C[:, 2] > -.04) & (s.C[:, 2] < .022))[0]      # inner flap behind the right coat front: hidden from outside, so it is lining
        L[q] = ix("lining"); print("flap faces", len(q))
        s.L = L
    def is_(s, k): return s.L == s.names.index(k)

    def edge(s, sel):
        """Dense samples (1/4 mm) along mesh edges selected by a boolean over Seg edges."""
        E = s.S.fe[sel]; A, B = s.U[E[:, 0]], s.U[E[:, 1]]; n = np.maximum(np.ceil(np.linalg.norm(B - A, axis=1) / .00025).astype(int), 1) + 1; i = np.repeat(np.arange(len(E)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); t = (k / (n[i] - 1))[:, None]
        return A[i] * (1 - t) + B[i] * t

    def border(s, a, b): A = np.isin(s.L, [s.names.index(k) for k in a.split()]); B = np.isin(s.L, [s.names.index(k) for k in b.split()]); return (A[s.S.a] & B[s.S.b]) | (B[s.S.a] & A[s.S.b])

    def line(s, pts, q, reach=.012):
        """Distance and unit offset direction of texels q from sampled points."""
        d = np.full(len(s.p), 9., np.float32); v = np.zeros_like(s.p); k = np.nonzero(q)[0]
        if len(pts) == 0 or len(k) == 0: return d, v
        D, i = cKDTree(pts).query(s.p[k], distance_upper_bound=reach); f = np.isfinite(D); k, i = k[f], i[f]; d[k] = D[f]; v[k] = (s.p[k] - pts[i]) / np.maximum(D[f], 1e-6)[:, None]; return d, v

    def raster(s):
        g = s.g; m = g.raster(RES); hit = np.zeros(len(g.F), bool); hit[m["fid"][m["mask"]]] = True; k = np.nonzero(~hit)[0]          # sub-texel faces get their centroid texel
        c = np.clip((g.UV[g.F[k]].mean(1) * RES - .5).round().astype(int), 0, RES - 1); q = ~m["mask"][c[:, 1], c[:, 0]]; k, c = k[q], c[q]
        M = m["mask"]; M[c[:, 1], c[:, 0]] = True; m["fid"][c[:, 1], c[:, 0]] = k; m["pos"][c[:, 1], c[:, 0]] = g.P[g.F[k]].mean(1); m["nrm"][c[:, 1], c[:, 0]] = unit(g.N[g.F[k]].mean(1)); m["tan"][c[:, 1], c[:, 0]] = g.T[g.F[k], :3].mean(1)
        s.mask = M; s.p, s.nv, s.t, s.f = m.pop("pos")[M], m.pop("nrm")[M], m.pop("tan")[M], m["fid"][M]; A, B, C = (s.U[s.W[s.f, k]].astype(np.float32) for k in range(3)); e1, e2, d = B - A, C - A, s.p - A
        a, b, c, u, v = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1), (d * e1).sum(1), (d * e2).sum(1); q = a * c - b * b + 1e-30; y, z = (c * u - b * v) / q, (a * v - b * u) / q; s.bc = np.clip(np.stack([1 - y - z, y, z], 1), 0, 1).astype(np.float32); s.bc /= s.bc.sum(1, keepdims=True)
        del m; s.n = unit(np.einsum('ijk,ij->ik', s.cn.astype(np.float32)[s.f], s.bc)).astype(np.float32); s.nb = s.n.copy(); del A, B, C, e1, e2, d          # crisp split normals: target of the normal map

    def panels(s):
        """Flattened cloth coordinates per face corner (F,3,2), metres."""
        C, U = s.C, s.U; uv = np.zeros((len(C), 3, 2)); yy = np.arange(0, .6, .02); sl = np.arange(.53, .86, .015); x, y, z = C.T; h, r, t = hat(C); n = s.S.fn @ AX
        def run(sel, cx, cz, R, face, cut=True, flat=False):                             # face = azimuth (deg) of the panel centre; the cut runs opposite
            th = lambda p: (np.degrees(np.arctan2(p[:, 0] - cx(p[:, 1]), p[:, 2] - cz(p[:, 1]))) - face + 180) % 360 - 180
            def init(p, c): a, b = th(p), th(c); a = b + (a - b + 180) % 360 - 180; return np.stack([np.radians(a) * R, p[:, 1] - .8 * flat * np.hypot(p[:, 0] - cx(p[:, 1]), p[:, 2] - cz(p[:, 1]))], 1)      # flat: cone instead of cylinder, so shoulder tops keep their depth
            k = np.nonzero(sel)[0]
            if len(k): uv[k] = flatten(U, s.W, k, init, th if cut else None, spread=12 if flat else 0)
        k0 = lambda v: (lambda q: np.full(len(q), v)); arm = s.is_("sleeve"); leg = s.is_("legs")
        co = s.is_("coat"); parts = []; tb = lambda p: (np.degrees(np.arctan2(p[:, 0] + .02, p[:, 2] - .01)) + 8.5 + 180) % 360 - 180; a = tb(C)      # the coat is twisted: its side seams lie on a plane turned by 8.5 deg
        for lo, hi, fc in ((91, 269, 180), (-1, 91, 50), (-91, 0, -50)):   # back, then the two fronts; overlapping flattenings meet at the side/shoulder seams
            b = np.where(a < 0, a + 360, a) if lo > 80 else a; uv[co] = 0; run(co & (b > (lo - 14 if lo > 0 or lo < -80 else lo)) & (b < (hi + 14 if hi > 0 else hi)), k0(-.02), k0(.01), .11, fc, False, True); parts.append((uv.copy(), lo))
        s.coat_uv = parts, tb
        for sg in (1, -1):
            a = arm & (x * sg > 0); c = tube(C, a, sl, .012); run(a, lambda q, c=c: np.interp(q, sl, c[:, 0]), lambda q, c=c: np.interp(q, sl, c[:, 1]), .033, 60 * sg)
            l = leg & np.where(y < .52, x > (.0 if sg > 0 else -9), False) & np.where(sg > 0, x > 0, x < 0) if sg > 0 else leg & ~((y < .52) & (x > 0)); q = l & (y < .5); c = tube(C, q, yy[2:24], .012)
            run(l, lambda q, c=c: np.interp(q, yy[2:24], c[:, 0]), lambda q, c=c: np.interp(q, yy[2:24], c[:, 1]), .04, 20 * sg)
        run(s.is_("vest"), k0(-.02), k0(-.03), .09, 0, False); run(s.is_("head"), k0(-.003), k0(.02), .05, 0)
        H = s.is_("hat"); out = H & (h < .005) & ((abs(t) > 55) & (r > np.where(abs(t) < 65, 1.34, 1.22)) | (n < -.2)); s.top = H & ~out & (h > -.02) & (n > .5); s.brim = H & (h < -.035) & (n > .3); s.under = H & (h < -.045) & (n <= .3) & (r > 1.25); s.brim |= out & (n > 0); s.under = s.under & ~out | out & (n <= 0); wall = H & ~s.top & ~s.brim & ~s.under
        k = np.nonzero(wall)[0]; ex = unit(np.cross([0, 0, 1.], AX)); ez = np.cross(AX, ex); th = lambda p: hat(p)[2]
        def init(p, c): a, b = th(p), th(c); a = b + (a - b + 180) % 360 - 180; return np.stack([np.radians(a) * .05, hat(p)[0]], 1)
        uv[k] = flatten(U, s.W, k, init, th)
        k = np.nonzero(s.top | s.brim)[0]; q = U[s.W[k]] - HO; uv[k] = np.stack([q @ ex, q @ ez], -1); return uv

    def paint(s):
        s.raster(); p, f = s.p, s.f; x, y, z = p.T; N = len(p); at = lambda k: s.is_(k)[f]; E = s.S.fe; vn = np.zeros((len(s.U), 3)); np.add.at(vn, s.W.ravel(), s.cn.reshape(-1, 3)); vn = unit(vn)[:, 1]
        for _ in range(25): vn = .5 * vn + .5 * np.bincount(E.ravel(), vn[E[:, ::-1]].ravel(), len(vn)) / np.maximum(np.bincount(E.ravel(), minlength=len(vn)), 1)
        ny = (vn[s.W[f]] * s.bc).sum(1).astype(np.float32)                   # smoothed upward-facing term for the print grading
        col, ro, me = np.full(N, 20., np.float32), np.full(N, .85, np.float32), np.zeros(N, np.float32); em = np.zeros(N, np.float32)
        def put(w, c=None, r=None, m=None):
            for A, v in ((col, c), (ro, r), (me, m)):
                if v is not None: A += (v - A) * w
        def bump(v, slope):                                                  # height gradient along v
            k = np.nonzero(slope)[0]; s.n[k] = unit(s.n[k] - v[k] * np.asarray(slope)[k][:, None])
        groove = lambda d, w: np.where(d < w, -np.sin(np.pi * np.clip(d / w, 0, 1)), 0)             # slope of a rounded groove, d = distance to its centre
        # --- base cloth with a regular print: dot radius and brightness grade only where the sheet shows large dots
        coat, slv, vest, legs, head, hatm, band, coll, lin, belt, buck, glove, sole = map(at, ("coat", "sleeve", "vest", "legs", "head", "hat", "band", "collar", "lining", "belt", "buckle", "glove", "sole")); cloth = coat | slv
        uv = np.einsum('ijk,ij->ik', s.panels().astype(np.float32)[f], s.bc); k = np.nonzero(coat)[0]; a = s.coat_uv[1](p[k])
        for U_, lo in s.coat_uv[0]: q = abs(a) > 91 if lo > 80 else (abs(a) <= 91) & ((a >= 0) == (lo > -80)); uv[k[q]] = np.einsum('ijk,ij->ik', U_[f[k[q]]], s.bc[k[q]])
        P = .0043; k = np.nonzero(hatm & ~(s.top | s.brim | s.under)[f])[0]; h_, _, t_ = hat(p[k].astype(float)); tt = np.radians(np.arange(-180, 180.5, .5)); arc = np.r_[0, np.cumsum(np.hypot(np.diff(.050 * np.sin(tt)), np.diff(.056 * np.cos(tt))))]; nd = round(arc[-1] / (P * np.sqrt(2))); uv[k] = np.stack([np.interp(t_, np.degrees(tt), arc / arc[-1] * nd * P * np.sqrt(2)), h_ * 1.03], 1)
        a = np.stack([uv[:, 0] + uv[:, 1], uv[:, 0] - uv[:, 1]], 1) / np.sqrt(2) / P; d = np.linalg.norm(a - np.floor(a) - .5, axis=1) * P
        base = np.select([cloth, vest, legs, head, hatm], [33, 28, 27, 21, 24], 20.); dot = np.select([cloth, vest, legs, head, hatm], [70, 62, 60, 62, 60], 20.)
        boot_y = np.where(x < 0, .239 + .024 * ss(-.128, -.07, x), .262 - .5 * (x - .075)); boot = legs & (y < boot_y); base[boot], dot[boot] = 13, 32
        h, r_, th = (np.concatenate(q).astype(np.float32) for q in zip(*(hat(q) for q in np.array_split(p, 16)))); lx, lz = np.where(x < 0, -.103, .129), np.where(x < 0, -.084, .082); rad = np.hypot(x - lx, z - lz)
        g = np.zeros(N); g = np.where(cloth, ss(.45, .95, ny) * ss(.855, .885, y), g); g = np.where(boot, .6 * ss(.35, 1, ny) * ss(.026, .080, rad) * ss(.060, .030, y), g)
        tp, br = s.top[f], s.brim[f]; g = np.where(tp, .75 + .25 * ss(-.02, .03, z), g); g = np.where(br, .35 + .55 * ss(1.35, 2.0, r_), g); g = np.where(hatm & ~tp & ~br, .5 * ss(-.012, .022, h), g)
        R = .00125 + .00065 * g; dot = dot + (np.where(boot, 84, np.where(cloth, 120, 158)) - dot) * g; w = ss(.0003, -.0003, d - R) * (cloth | vest | legs | head | hatm) * ~s.under[f] * np.where(boot, ss(.050, .085, y), 1) * ~(hatm & ~tp & ~br & (h < -.045) & ((r_ > 1.18) | (s.n @ AX < -.3)))
        col[:] = base + (dot - base) * w; put(s.under[f], 9, .9, .5); put(boot, r=.46 - .06 * w); put(cloth | vest | legs & ~boot | head | hatm, r=.88)
        put(coll, 6, .8, .75); put(lin, 1, .95, 1); put(band, 7, .40, .2); put(belt, 15, .45); put(buck, 40, .42, .7); put(glove, 15, .48); put(sole, 11, .8)
        del uv, a, d, base, dot, g, R, w, ny, rad, lx, lz
        wl_ = (abs(s.n @ AX) < .6) & (h > -.075) & (h < -.005) & (r_ < 1.35) & (hatm | band); T = lambda a: np.stack([np.ones(len(a))] + [q(k * np.radians(a)) for k in range(1, 6) for q in (np.cos, np.sin)], 1)
        hp_, rp_, tp_ = hat(s.edge(s.border("band", "hat"))); up_ = hp_ > -.045; w_ = np.zeros(11)
        for gate in (1, .004, .002, .001): e_ = abs(hp_ - T(tp_) @ w_) < gate if gate < 1 else up_; e_ &= up_; w_ = np.linalg.lstsq(T(tp_[e_]), hp_[e_], rcond=None)[0]
        k = np.nonzero(wl_)[0]; dt_ = h[k] - T(th[k]) @ w_; band[k] = np.where(abs(dt_) < .006, dt_ < 0, band[k]); q = k[dt_ < 0]; col[q] = np.where(band[q], 7, col[q]); ro[q] = np.where(band[q], .40, ro[q]); me[q] = np.where(band[q], .2, me[q]); q = k[(dt_ >= 0) & (dt_ < .006)]; col[q] = np.maximum(col[q], 24); ro[q], me[q] = .88, 0
        lo_ = hp_ < -.045; w2 = np.zeros(11)
        for gate in (1, .004, .002, .001): e_ = lo_ & ((abs(hp_ - T(tp_) @ w2) < gate) if gate < 1 else True); w2 = np.linalg.lstsq(T(tp_[e_]), hp_[e_], rcond=None)[0]
        d2 = h[k] - T(th[k]) @ w2; q = k[(d2 > 0) & (d2 < .004) & (dt_ < -.004)]; band[q] = True; col[q], ro[q], me[q] = 7, .40, .2; q = k[(abs(d2) < .0009) & (dt_ < -.004)]; col[q], ro[q], me[q] = 5, .9, 0
        q = k[abs(dt_) < .0011]; col[q], ro[q], me[q] = 5, .9, 0                # matte rim: no edge glints
        # --- satin band: smooth barrel normals fitted to the wall
        i = band & (abs(s.n @ AX) < .5); t = np.radians(th[i]); B = np.stack([np.ones(i.sum())] + [q(k * t) for k in range(1, 5) for q in (np.cos, np.sin)], 1); j = np.arange(0, i.sum(), 7); s.n[i] = unit(B @ np.linalg.lstsq(B[j], s.n[i][j], rcond=None)[0])
        # --- lenses: outline traced along the sculpted rim, in unrolled head coordinates
        fr = head; un = lambda q: np.stack([np.arctan2(q[:, 0] + .003, q[:, 2] - .02) * .05, q[:, 1]], 1); E = s.S.fe; le = np.linalg.norm(s.U[E[:, 0]] - s.U[E[:, 1]], axis=1); G = sp.coo_matrix((le * np.where(s.S.cv + s.S.cx > .35, .08, 1), E.T), (len(s.U),) * 2).tocsr(); G = G + G.T; q2 = un(p); lens = np.zeros(N); frame = np.zeros(N); rim_ = np.zeros(N); s.lens = []
        for sg, pk in ((-1, LENS_L), (1, LENS_R)):
            v = [s.W[s.S.hit(*q)][0] for q in pk]; path = []
            for a_, b_ in zip(v, v[1:]):
                pr = dijkstra(G, indices=a_, return_predecessors=True)[1]; o = [b_]
                while o[-1] != a_: o.append(pr[o[-1]])
                path += o[::-1]
            o = []
            for q in path:                                                   # erase out-and-back spurs
                o = o[:len(o) - o[::-1].index(q)] if q in o[-60:] else o + [q]
            path = o; Q = un(s.U[path]); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; k = np.r_[True, np.diff(L_) > 1e-7]; tt = np.arange(0, L_[-1], .0003); Q = np.stack([gaussian_filter1d(np.interp(tt, L_[k], Q[k, c]), 11, mode="nearest") for c in (0, 1)], 1); s.lens.append(Q)
            top = np.array([[Q[-1, 0], 1.08], [Q[0, 0], 1.08]]); Z = np.vstack([Q, top]); near = np.nonzero(fr & (q2[:, 0] * sg > -.03))[0]; qq = q2[near]; D = cKDTree(Q).query(qq)[0]; inn = np.zeros(len(near), bool)
            for A, B_ in zip(Z, np.roll(Z, -1, 0)):
                c = (A[1] > qq[:, 1]) != (B_[1] > qq[:, 1])
                if c.any(): inn[c] ^= qq[c, 0] < (B_[0] - A[0]) * (qq[c, 1] - A[1]) / (B_[1] - A[1]) + A[0]
            sd = np.where(inn, -D, D); hp = .031 - p[near, 2]; rr = .011; sl = np.minimum(np.maximum(sd + rr, hp + rr), 0) + np.hypot(np.maximum(sd + rr, 0), np.maximum(hp + rr, 0)) - rr   # rounded outer corner
            s1 = sl + .0011; lens[near] = np.maximum(lens[near], ss(.00025, -.00025, s1)); frame[near] = np.maximum(frame[near], np.maximum(ss(.0021, .0016, sd), ss(.0026, .0021, sl)))
            ex = un(np.array([s.U[s.W[s.S.hit(*q)][0]] for q in ((270, -10, 1016), (270, -19, 1027))])) if sg < 0 else np.array([[Q[-1, 0], 1.012], [Q[-1, 0], 1.035]]); Qe = np.vstack([Q, ex]); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Qe, axis=0), axis=1))]; k = np.r_[True, np.diff(L_) > 1e-7]; tt = np.arange(0, L_[-1], .0003); Qe = np.stack([gaussian_filter1d(np.interp(tt, L_[k], Qe[k, c]), 14, mode="nearest") for c in (0, 1)], 1)
            De, ie = cKDTree(Qe).query(qq); tg = np.gradient(Qe, axis=0)[ie]; dv = qq - Qe[ie]; end = (ie > 0) & (ie < len(Qe) - 1); s_ = np.sign(tg[:, 0] * dv[:, 1] - tg[:, 1] * dv[:, 0]); s_ *= 1 if np.median(s_[inn & (D > .004) & end]) < 0 else -1      # + = outside the lens
            rim_[near] = np.maximum(rim_[near], ss(.00060, .00025, abs(De - .0032)) * (s_ > 0) * end); s.rimd = getattr(s, "rimd", np.full(N, 9.)); s.rimd[near] = np.minimum(s.rimd[near], De)      # outline strand the web ties into
            t_ = (qq[:, 0] - (.024 if sg > 0 else -.031)) * np.cos(.30) - (qq[:, 1] - .982) * np.sin(.30); k = ss(.0033, .0029, abs(t_)) + ss(.0010, .0006, abs(t_ - .0062)); col_l = 206 + 40 * k; put_ = lens[near] > 0; e_ = np.zeros(len(near)); e_[put_] = col_l[put_]; s.lc = getattr(s, "lc", np.zeros(N)); s.lc[near] = np.maximum(s.lc[near], e_)
        rim_ *= (lens < .01) * head; bridge = ss(.0024, .0019, abs(y - .9905 + 9 * (x + .004) ** 2)) * (abs(x + .004) < .014) * (z > .05) * fr; frame = np.maximum(frame, bridge)
        put(frame, 7, .3, 0); put(lens, s.lc, .38, 0); em += lens * s.lc / 255 * .30; k = lens > .02; s.n[k] = unit(np.stack([(x[k] + .003) / .056 * .8, 0 * x[k] - .05, .35 + (z[k] - .017) / .068], 1))
        # --- web: 16 even radials from between the lenses, straight cross-segments. Laid out on a plain cylinder round the head, so cloth folds
        #     cannot bend it; each distance is divided by its slope along the surface, so every line keeps one width
        ring = 16; stp = 2 * np.pi / ring; k = np.nonzero(head)[0]; P_ = p[k].astype(float); nn = unit(s.nv[k].astype(float))
        def strands(P_):
            u, v = np.arctan2(P_[:, 0] + .0002, P_[:, 2] + .006) * .072, P_[:, 1] - .991; rho, an = np.hypot(u, v), np.arctan2(u, -v); c = (an / stp + .5) % 1 - .5
            fr_ = .5 - abs(c); return rho * np.sin(c * stp), rho * np.cos(fr_ * stp) / np.cos(stp / 2)      # distance to the nearest radial; radius at which a straight chord joins two radials
        r0, a0 = strands(P_); g_ = [np.stack(q, 1) for q in zip(*[((r1 - r0) / 1e-6, (a1 - a0) / 1e-6) for r1, a1 in (strands(P_ + 1e-6 * e_) for e_ in np.eye(3))])]
        sl_ = [np.clip(np.linalg.norm(G_ - nn * (G_ * nn).sum(1, keepdims=True), axis=1), .15, 4) for G_ in g_]; da = (a0 / .0175 + .5) % 1 * .0175 - .00875
        da[a0 < .00875] = 9; wl = np.zeros(N); wl[k] = ss(.00060, .00025, np.minimum(abs(r0) / sl_[0], abs(da) / sl_[1])); face = head & (frame + lens < .01)
        top_ = s.edge(s.border("head", "band") | s.border("head", "hat")); wl[k] = np.maximum(wl[k], ss(.00060, .00025, abs(cKDTree(top_).query(P_)[0] - .0009)) * (s.rimd[k] > .007)); wl[(s.rimd < .0032) & (rim_ < .5)] = 0; s.rimd = None      # strand along the upper mask edge closes the temples
        put(np.maximum(wl * face, rim_), 140, .8)
        s.lc = s.nb0 = None; del q2, wl, face, P_, nn, r0, a0, g_, sl_, da, frame, bridge, h, th
        # --- seams, piping, stitching
        cv = s.S.cv + s.S.cx; clothf = s.is_("coat") | s.is_("sleeve"); cf = lambda k: k[s.S.a] & k[s.S.b]; front = s.edge(s.border("coat sleeve", "lining")); d1, v1 = s.line(front, cloth, .03)
        put(ss(.0009, .0005, d1) * cloth, 92 - 58 * ss(.24, .19, y)); st = lambda d, c, u: ss(.00045, .00015, abs(d - c))
        fe = cloth & (y > .19) & (y < .86) & (z > -.02); put(st(d1, .0046, 0) * cloth, 13); bump(v1, groove(abs(d1 - .0046), .0011) * np.sign(d1 - .0046) * .5 * cloth)
        cuffy = s.is_("sleeve") & (s.C[:, 1] < .615); cc = s.edge(cf(cuffy) & (s.S.cv > .5)); d3, _ = s.line(cc, slv & (y < .62), .006); put(ss(.0009, .0004, d3), 7)
        for sg in (1, -1):                                                   # cuff rings: harmonic fit through the sculpted edges, so the piping runs true
            e = s.edge(cf(cuffy & (s.C[:, 0] * sg > 0)) & (s.S.cx > .6) & (s.S.l < .02)); ys = np.arange(.53, .62, .01); c = tube(s.C, s.is_("sleeve") & (s.C[:, 0] * sg > 0), ys, .012); ax = unit(np.array([c[-1, 0] - c[0, 0], ys[-1] - ys[0], c[-1, 1] - c[0, 1]])); o = np.array([c[4, 0], ys[4], c[4, 1]])
            u = unit(np.cross(ax, [0, 0, 1.])); v = np.cross(ax, u); q = lambda P: ((P - o) @ ax, np.arctan2((P - o) @ v, (P - o) @ u)); te, ae = q(e); B = lambda a: np.stack([np.ones(len(a))] + [f_(k * a) for k in (1, 2, 3) for f_ in (np.cos, np.sin)], 1)
            k = np.nonzero(slv & (y < .62) & (x * sg > 0))[0]; tx, ax_ = q(p[k])
            for t0 in CUFF[sg]:
                w = np.zeros(7); w[0] = t0
                for gate in (.012, .007, .004, .0025, .0018): m = abs(te - B(ae) @ w) < gate; w = np.linalg.lstsq(np.vstack([B(ae[m]), np.diag([0, 2, 2, 4, 4, 6, 6]) * .3 * np.sqrt(m.sum() / 10)]), np.r_[te[m], np.zeros(7)], rcond=None)[0]
                dt = tx - B(ax_) @ w; full = np.zeros(N); full[k] = ss(.0008, .0004, abs(dt + .0002)); put(full, 88); full[k] = st(dt, -.0040, 0); put(full, 11)
        cs = s.edge(cf(clothf & ~cuffy) & (s.S.cv > .45) & (s.S.l < .02) & (s.U[s.S.fe].mean(1)[:, 1] > .2)); arms = s.edge(s.border("coat", "sleeve") & (s.U[s.S.fe].mean(1)[:, 1] > .72)); d4, v4 = s.line(np.vstack([arms]), cloth, .006); put(ss(.0009, .0004, d4), 9); d5, v5 = s.line(s.edge(s.border("coat", "collar")), cloth, .006); put(ss(.0011, .0005, d5), 8)
        bk = s.backseam(); d6, v6 = s.line(bk, coat & (z < 0), .008); put(ss(.0008, .0004, d6), 9); put(st(d6, .0034, 0), 14)
        be = s.edge(s.border("belt", "vest legs lining")); d7, v7 = s.line(be, belt, .01); put(ss(.0010, .0004, d7), 9); put(st(d7, .0034, 0), 46)
        self_edges = s.edge(s.border("vest", "head")); d8, v8 = s.line(self_edges, vest | head, .012); put(ss(.0010, .0005, d8), 8); put(st(d8, .0085, 0) * vest, 11)
        so = s.edge(s.border("legs", "sole")); d9, v9 = s.line(so, legs | sole, .008); put(ss(.0009, .0004, d9), 4); put(st(d9, .0030, 0) * sole, 46)
        del v1, v4, v5, v6, v7, v8, v9, d3, d4, d5, d6, d7, d8, d9
        # --- vest: yoke seam, overlap edge, four pairs of buttons
        fz = vest & (z > .03); c0 = -.0235
        def seam(q, d, gv, dark=9, w=.0008, light=0):
            put(q * ss(w, w * .4, abs(d)), dark); bump(gv, np.where(q, groove(abs(d), .0016) * np.sign(d) * .7, 0))
            if light: put(q * ss(.0006, .0003, abs(d - .0011)), light)
        X, Y = np.broadcast_to(np.float32([1, 0, 0]), p.shape), np.broadcast_to(np.float32([0, 1, 0]), p.shape); yo = .8735 + .05 * (x - c0) + .9 * (x - c0) ** 2; seam(fz, y - yo, Y, light=70)
        ov = c0 + np.interp(y, [.65, .70, .80, .875], [.0335, .0365, .0425, .044]); seam(fz & (y < yo), ov - x, -X, light=66)
        for yy, wx in ((.848, .037), (.797, .0355), (.744, .032), (.692, .028)):
            for sg in (-1, 1): s.button(put, bump, fz, c0 + sg * wx, yy, .0056)
        # --- coat front buttons and buttonholes
        for bx, by in ((-76, 792), (-77, 732), (-79, 676), (-84, 604), (-97, 536)): s.button(put, bump, coat, None, None, .0062, s.S.hit(330, bx, by))
        for by in (.792, .732, .676, .604, .536): j = coat & (abs(x) < .09) & (z > .02) & (x > -.02); q = j & (d1 > .009) & (d1 < .021); put(q * ss(.0009, .0004, abs(y - by)), 8); put(q * ss(.0006, .0003, abs(abs(y - by) - .0013)), 62)
        # --- trousers: fly, thigh panels, boot tops
        tr = legs & ~boot; s.fly = tr & (y > .522) & (y < .622) & (z > .03); fx = np.interp(y, [.52, .62], [-.009, -.019]); seam(s.fly, x - fx, X, light=60)
        for sg, xo in ((-1, lambda q: -.0885 + .016 * ss(.47, .6, q)), (1, lambda q: .050 - .01 * ss(.5, .6, q))):
            q = tr & (s.n[:, 2] > .0) & ((x < -.022) if sg < 0 else (x > .012)) & (z > -.02); dx, dy = sg * (xo(y) - x), y - .431; rr = .014; sd = -(np.minimum(np.maximum(rr - dx, rr - dy), 0) + np.hypot(np.maximum(rr - dx, 0), np.maximum(rr - dy, 0)) - rr); g_ = np.where((dx < dy)[:, None], -sg * X, Y); seam(q & (y < .60), sd, g_, light=60)
        bt = y - boot_y; q = legs & (abs(bt) < .01); put(q * ss(.0010, .0005, abs(bt)), 6); put(q * ss(.0008, .0004, abs(bt + .0018)), 78); put(q * st(bt, -.0052, 0), 34); bump(Y, np.where(q, groove(abs(bt), .002) * np.sign(bt) * .8, 0))
        # --- buckle: bevelled dark frame, recessed plate, prong; belt eyelets and keeper
        yb = y - .035 * (x + .02); bx, by = x + .0742, yb - .6382; box = lambda a_, b_, r_: np.hypot(np.maximum(abs(bx) - a_ + r_, 0), np.maximum(abs(by) - b_ + r_, 0)) + np.minimum(np.maximum(abs(bx) - a_ + r_, abs(by) - b_ + r_), 0) - r_
        sd = box(.0066, .0106, .0018); q = buck & (s.n[:, 2] > .3); put(q * ss(.0002, -.0002, sd), 9, .6, .2); put(q * ss(.0006, .0002, abs(sd)), 84, .35, .7); pr = q & (sd < 0); put(pr * ss(.0014, .0010, abs(by)) , 70, .35, .7)
        for ex_ in (-.044, -.032, -.020): d = np.hypot(x - ex_, yb - .6372); put(belt * ss(.0019, .0015, d), 3); put(belt * ss(.0006, .0002, abs(d - .0023)), 70, .35, .6)
        k = np.maximum(abs(x + .003) - .0042, -9); put(belt * ss(.0006, .0002, abs(k)), 66); put(belt * (k < -.0006), 21)
        # --- output
        ao = s.ao(); a_ = (ao[s.W[f]] * s.bc).sum(1); a_ = a_ + (1 - a_) * lens; col *= .82 + .18 * a_
        ro += (1 - ro) * np.clip(1.3 * (1 - a_), 0, .8) * (1 - lens); me *= np.clip(a_ * 1.2, 0, 1)
        nv = unit(s.nv); t = unit(s.t - nv * (s.t * nv).sum(1, keepdims=True)); w4 = s.g.T[s.g.F[f, 0], 3:4]; bt_ = np.cross(nv, t) * w4; n = np.stack([(s.n * t).sum(1), (s.n * bt_).sum(1), np.maximum((s.n * nv).sum(1), .12)], 1); n = unit(n)
        im = lambda v: (lambda I: (I.__setitem__(s.mask, v), I)[1])(np.zeros((RES, RES) + np.shape(v)[1:], np.float32))
        def half(v):                                                         # mask-aware 2x2 box filter
            I, M = im(v), s.mask.astype(np.float32); q = lambda A: A.reshape(RES // 2, 2, RES // 2, 2, *A.shape[2:]).mean((1, 3)); m = q(M); return q(I) / np.maximum(m, .01)[..., None], m > 0
        d8 = lambda I, M: GLB.dilate(np.clip(I + .5, 0, 255).astype(np.uint8), M)
        s.g.set_image("albedo", d8(np.repeat(im(col)[..., None], 3, 2), s.mask)); nn, M = half(n); s.g.set_image("normal", d8(unit(nn) * 127.5 + 127.5, M)); o, _ = half(np.stack([.25 + .75 * a_, ro, me], 1)); s.g.set_image("orm", d8(o * 255, M))
        e, _ = half(np.repeat(em[:, None], 3, 1)); s.g.set_image("emissive", np.clip(e * 255 + .5, 0, 255))

    def button(s, put, bump, q, bx, by, R, face=None):
        """Domed coat button with a rolled rim and four holes, laid on the surface."""
        p = s.p
        if face is None: k = np.nonzero(q & (np.hypot(p[:, 0] - bx, p[:, 1] - by) < .002))[0]; c = p[k].mean(0); n = unit(s.nb[k].mean(0))
        else: c = s.C[face]; k = np.nonzero(q & (np.linalg.norm(p - c, axis=1) < .004))[0]; n = unit(s.nb[k].mean(0)); c = c + n * ((p[k] - c) @ n).mean()
        i = np.nonzero(q & (np.linalg.norm(p - c, axis=1) < R * 1.6))[0]; d = p[i] - c; u = unit(np.cross([0, 1., 0], n)); v = np.cross(n, u); a, b = d @ u, d @ v; r = np.hypot(a, b); w = np.zeros(len(p)); full = lambda x: (w.__setitem__(slice(None), 0), w.__setitem__(i, x), w.copy())[2]
        put(full(ss(R * 1.22, R * 1.05, r)), 6); put(full(ss(R + .0002, R - .0002, r)), 30, .45); put(full(ss(.0007, .0003, abs(r - R * .86))), 86, .4)
        holes = np.min([np.hypot(a - sx * R * .27, b - sy * R * .27) for sx in (-1, 1) for sy in (-1, 1)], 0); put(full(ss(.0008, .0004, holes)), 3)
        g = np.zeros_like(p); g[i] = (a[:, None] * u + b[:, None] * v) / np.maximum(r, 1e-6)[:, None]; t = r / R; bump(g, full(np.where(t < 1.0, .9 * np.interp(t, [0, .55, .7, .86, 1.0], [0, 0, .8, 0, -1.0]), 0)))

    def backseam(s):
        """Centre-back seam: straight run through the sculpted groove."""
        ys = np.arange(.36, .925, .002); xs = np.interp(ys, BACK[:, 1] / 1000, BACK[:, 0] / 1000); k = np.nonzero(s.is_("coat") & (s.S.fn[:, 2] < -.2))[0]; t = cKDTree(s.C[k][:, :2]); P = np.stack([xs, ys], 1); d, i = t.query(P, k=6); w = 1 / (d + 1e-4); z = (s.C[k][i][..., 2] * w).sum(1) / w.sum(1)
        P = np.stack([xs, ys, gaussian_filter1d(z, 4)], 1); T = cKDTree(s.p[s.is_("coat")[s.f]]); q = s.p[s.is_("coat")[s.f]]; return q[T.query(P)[1]]

    def ao(s, rays=48, reach=.25):
        """Per-vertex ambient occlusion (needs embreex; falls back to 1)."""
        try: from embreex import rtcore_scene as rs; from embreex.mesh_construction import TriangleMesh
        except ImportError: return np.ones(len(s.U))
        sc = rs.EmbreeScene(); TriangleMesh(sc, s.U[s.W].astype(np.float32)); n = np.zeros((len(s.U), 3)); np.add.at(n, s.W.ravel(), s.cn.reshape(-1, 3)); n = unit(n); r = np.random.default_rng(0); o = np.zeros(len(n))
        for _ in range(rays): d = unit(n + unit(r.normal(size=n.shape)) * .999); t = sc.run((s.U + n * 4e-4).astype(np.float32), d.astype(np.float32), query="DISTANCE"); o += np.clip(t / reach, 0, 1)
        o /= rays; E = s.S.fe
        for _ in range(3): a = np.bincount(E.ravel(), o[E[:, ::-1]].ravel(), len(o)) / np.maximum(np.bincount(E.ravel(), minlength=len(o)), 1); o = .5 * o + .5 * a
        return np.clip(o * 1.15, 0, 1)


LENS_L = [(0, -13, 1000, -30), (0, -20, 992, -30), (0, -34, 985, -30), (0, -46, 989, -30), (270, 30, 980), (270, 8, 1001)]
LENS_R = [(0, 4, 1012, -30), (0, 12, 999, -30), (0, 33, 988, -30), (0, 45, 993, -30), (40, 10, 975), (40, 24, 995)]
CUFF = {1: (.0165, -.0145, -.0440), -1: (.0135, -.0190, -.0480)}   # ring heights along the forearm axis, metres
BACK = np.array([(35, 350), (32, 450), (32, 500), (35, 580), (35.5, 640), (35, 700), (37, 760), (35.5, 840), (31, 880), (23, 924)], float)      # (x, y) mm

if __name__ == "__main__":
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models/spiderman_noir.glb"
    if len(sys.argv) > 1: src = sys.argv[1]
    else: src = Path(tempfile.mkdtemp()) / "in.glb"; src.write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show", BASE]))
    P = Painter(src); P.paint(); P.g.save(out); import resource; print("saved", out, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "MB")
