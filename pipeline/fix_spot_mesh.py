#!/usr/bin/env python3
"""Clean The Spot high-poly mesh: delete floating junk, sever tail & arm-torso bridges, cap watertight, fair C1.

Outputs:
  - /home/antigravity/spider_pipeline/fixed_originals/the_spot.glb
  - /home/antigravity/spider_pipeline/fixed_originals/spot_fix_comparison.png

Original high-poly (/home/antigravity/spider_pipeline/originals/the_spot.glb) is read-only.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pygltflib
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import trimesh
from PIL import Image, ImageDraw

LIB_DIR = Path(__file__).resolve().parent / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

from blender_lock import blender_slot


def export_glb_pygltflib(src_glb: Path, pos: np.ndarray, idx: np.ndarray, out_glb: Path) -> None:
    """Write a clean valid GLB2 preserving the original pygltflib structure."""
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    idx = np.ascontiguousarray(idx, dtype=np.uint32).reshape(-1)
    pos_bytes = pos.tobytes()
    idx_bytes = idx.tobytes()

    orig = pygltflib.GLTF2().load(str(src_glb))
    gltf = pygltflib.GLTF2(
        asset=pygltflib.Asset(version="2.0", generator=orig.asset.generator or "fix_spot_mesh.py"),
        scene=0,
        scenes=[pygltflib.Scene(nodes=[0])],
        nodes=[pygltflib.Node(mesh=0)],
        meshes=[
            pygltflib.Mesh(
                primitives=[
                    pygltflib.Primitive(
                        attributes=pygltflib.Attributes(POSITION=0),
                        indices=1,
                        mode=pygltflib.TRIANGLES,
                    )
                ]
            )
        ],
        buffers=[pygltflib.Buffer(byteLength=len(pos_bytes) + len(idx_bytes))],
        bufferViews=[
            pygltflib.BufferView(
                buffer=0,
                byteOffset=0,
                byteLength=len(pos_bytes),
                target=pygltflib.ARRAY_BUFFER,
            ),
            pygltflib.BufferView(
                buffer=0,
                byteOffset=len(pos_bytes),
                byteLength=len(idx_bytes),
                target=pygltflib.ELEMENT_ARRAY_BUFFER,
            ),
        ],
        accessors=[
            pygltflib.Accessor(
                bufferView=0,
                byteOffset=0,
                componentType=pygltflib.FLOAT,
                normalized=False,
                count=int(pos.shape[0]),
                type=pygltflib.VEC3,
                min=[float(x) for x in pos.min(axis=0)],
                max=[float(x) for x in pos.max(axis=0)],
            ),
            pygltflib.Accessor(
                bufferView=1,
                byteOffset=0,
                componentType=pygltflib.UNSIGNED_INT,
                normalized=False,
                count=int(idx.shape[0]),
                type=pygltflib.SCALAR,
                min=[int(idx.min())],
                max=[int(idx.max())],
            ),
        ],
    )
    gltf.set_binary_blob(pos_bytes + idx_bytes)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(out_glb))


def compact_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove unreferenced vertices and remap faces."""
    used = np.zeros(len(verts), dtype=bool)
    used[faces.ravel()] = True
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()), dtype=np.int64)
    return verts[used].copy(), remap[faces].copy()


def keep_largest_component(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep only the largest face-connected component using union-find / scipy csgraph."""
    nv = len(verts)
    nf = len(faces)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = sp.coo_matrix((data, (rows, cols)), shape=(nv, nv))
    n_comp, labels = sp.csgraph.connected_components(adj + adj.T, directed=False)
    f_labels = labels[faces[:, 0]]
    counts = np.bincount(f_labels, minlength=n_comp)
    best = int(np.argmax(counts))
    kept_faces = faces[f_labels == best]
    cv, cf = compact_mesh(verts, kept_faces)
    return cv, cf, int(n_comp - 1)


def edge_stats(faces: np.ndarray) -> tuple[int, int]:
    """Return (boundary_edge_count, non_manifold_edge_count) for oriented triangle mesh."""
    e = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]],
    ])
    es = np.sort(e, axis=1)
    # Encode pair as int64
    nv = int(faces.max()) + 1
    keys = es[:, 0].astype(np.int64) * nv + es[:, 1].astype(np.int64)
    _, counts = np.unique(keys, return_counts=True)
    boundary = int((counts == 1).sum())
    non_manifold = int((counts > 2).sum())
    return boundary, non_manifold


def fit_poly2(u: np.ndarray, v: np.ndarray, val: np.ndarray, robust_iters: int = 4) -> np.ndarray:
    """Fit quadratic surface val(u, v) = c0 + c1*u + c2*v + c3*u^2 + c4*u*v + c5*v^2 with IRLS."""
    u0, v0 = float(np.median(u)), float(np.median(v))
    su = max(float(np.std(u)), 1e-4)
    sv = max(float(np.std(v)), 1e-4)
    un = (u - u0) / su
    vn = (v - v0) / sv
    A = np.column_stack([np.ones_like(un), un, vn, un * un, un * vn, vn * vn])
    w = np.ones_like(val)
    coef = np.zeros(6, dtype=np.float64)
    for _ in range(robust_iters):
        sw = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A * sw, val * sw[:, 0], rcond=None)
        res = val - A @ coef
        mad = float(np.median(np.abs(res))) * 1.4826 + 1e-5
        # Huber-like downweighting of outliers
        w = 1.0 / np.maximum(1.0, (np.abs(res) / (1.5 * mad)) ** 2)
    return np.array([u0, v0, su, sv, *coef], dtype=np.float64)


def eval_poly2(params: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u0, v0, su, sv = params[:4]
    c = params[4:]
    un = (u - u0) / su
    vn = (v - v0) / sv
    return c[0] + c[1] * un + c[2] * vn + c[3] * un * un + c[4] * un * vn + c[5] * vn * vn


def extract_boundary_loops(faces: np.ndarray) -> list[list[int]]:
    """Extract ordered boundary cycles (cap winding orientation) and verify pure 2-manifold boundary.

    If a surviving face owns directed half-edge (a -> b), the boundary edge has NO opposite (b -> a).
    The cap must own (b -> a), so we chain b -> a around each closed loop.
    """
    he = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]],
    ])
    nv = int(faces.max()) + 1
    fwd_keys = he[:, 0].astype(np.int64) * nv + he[:, 1].astype(np.int64)
    rev_keys = he[:, 1].astype(np.int64) * nv + he[:, 0].astype(np.int64)
    fwd_set = set(fwd_keys.tolist())

    # Boundary half-edges for the CAP: opposite of unpaired surviving half-edges.
    out_map: dict[int, list[int]] = defaultdict(list)
    in_deg: dict[int, int] = defaultdict(int)
    for idx in range(len(he)):
        if int(rev_keys[idx]) not in fwd_set:
            a, b = int(he[idx, 0]), int(he[idx, 1])
            # Cap runs b -> a
            out_map[b].append(a)
            in_deg[a] += 1

    # Check if any pinch vertex exists
    pinches = [u for u, nbrs in out_map.items() if len(nbrs) != 1 or in_deg.get(u, 0) != 1]
    if pinches:
        raise RuntimeError(f"Non-manifold boundary pinch vertices detected: {pinches[:10]} (total {len(pinches)})")

    visited = set()
    loops: list[list[int]] = []
    for start in list(out_map.keys()):
        if start in visited:
            continue
        loop = []
        cur = start
        while cur not in visited:
            visited.add(cur)
            loop.append(cur)
            cur = out_map[cur][0]
        if cur != start:
            raise RuntimeError("Open/broken boundary loop detected")
        loops.append(loop)
    loops.sort(key=len, reverse=True)
    return loops


def remove_pinch_faces(verts: np.ndarray, faces: np.ndarray, max_iters: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Delete triangles touching boundary pinch vertices or ear triangles with 2 boundary edges."""
    for _ in range(max_iters):
        nv = int(faces.max()) + 1
        he = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        fwd_keys = he[:, 0].astype(np.int64) * nv + he[:, 1].astype(np.int64)
        rev_keys = he[:, 1].astype(np.int64) * nv + he[:, 0].astype(np.int64)
        fwd_set = set(fwd_keys.tolist())

        out_deg: dict[int, int] = defaultdict(int)
        in_deg: dict[int, int] = defaultdict(int)
        bnd_edge_set = set()
        for i in range(len(he)):
            if int(rev_keys[i]) not in fwd_set:
                a, b = int(he[i, 0]), int(he[i, 1])
                out_deg[b] += 1
                in_deg[a] += 1
                bnd_edge_set.add((a, b))

        pinches = {u for u in set(out_deg) | set(in_deg) if out_deg[u] != 1 or in_deg[u] != 1}
        # Also remove dangling single-triangle ears (all 3 or 2 edges on boundary)
        e01 = [(int(f[0]), int(f[1])) in bnd_edge_set for f in faces]
        e12 = [(int(f[1]), int(f[2])) in bnd_edge_set for f in faces]
        e20 = [(int(f[2]), int(f[0])) in bnd_edge_set for f in faces]
        drop = np.zeros(len(faces), dtype=bool)
        if pinches:
            for ti, f in enumerate(faces):
                if int(f[0]) in pinches or int(f[1]) in pinches or int(f[2]) in pinches:
                    drop[ti] = True
        for ti in range(len(faces)):
            if int(e01[ti]) + int(e12[ti]) + int(e20[ti]) >= 2:
                drop[ti] = True
        if not drop.any():
            break
        faces = faces[~drop]
        verts, faces, _ = keep_largest_component(verts, faces)
    return verts, faces


def build_concentric_cap(
    verts: np.ndarray,
    loop: list[int],
    n_rings: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight concentric-ring triangle cap for a closed boundary loop.

    Loop vertices are ordered in the desired cap winding direction: triangle (loop[i], loop[i+1], inner[i])
    produces outward-compatible orientation with edge (loop[i] -> loop[i+1]) owned by the cap.
    """
    pts = verts[np.array(loop, dtype=np.int64)]
    k = len(loop)
    centroid = pts.mean(axis=0)

    # Edge length & effective radius
    nxt = np.roll(pts, -1, axis=0)
    mean_edge = float(np.linalg.norm(nxt - pts, axis=1).mean())
    radii = np.linalg.norm(pts - centroid[None, :], axis=1)
    r_mean = float(radii.mean())

    if n_rings is None:
        n_rings = max(5, min(22, int(round(r_mean / max(mean_edge * 1.25, 1e-4)))))

    # Smooth the loop profile iteratively as we shrink inward (soap-film contraction avoids folds on teardrop loops).
    ring_pts = [pts.copy()]
    cur = pts.copy()
    for r in range(1, n_rings + 1):
        # Smooth tangential shape toward rounded ellipse before shrinking
        t = r / (n_rings + 1.0)
        smooth_iters = 6 + r * 4
        s = cur.copy()
        for _ in range(smooth_iters):
            s = 0.5 * s + 0.25 * (np.roll(s, -1, axis=0) + np.roll(s, 1, axis=0))
        rc = s.mean(axis=0)
        target_r = 1.0 - t
        cur_radii = np.linalg.norm(s - rc[None, :], axis=1)
        mean_cr = max(float(cur_radii.mean()), 1e-6)
        next_ring = rc[None, :] + (s - rc[None, :]) * ((r_mean * target_r) / mean_cr)
        next_ring = next_ring + (centroid - rc)[None, :] * 0.35
        ring_pts.append(next_ring)
        cur = next_ring

    new_verts_list = []
    # Index 0..k-1 are existing boundary vertex ids
    ring_indices: list[list[int]] = [list(loop)]
    base_idx = len(verts)
    for r in range(1, n_rings + 1):
        arr = ring_pts[r]
        ids = list(range(base_idx, base_idx + k))
        new_verts_list.append(arr)
        ring_indices.append(ids)
        base_idx += k

    # Center vertex
    center_id = base_idx
    new_verts_list.append(ring_pts[-1].mean(axis=0, keepdims=True))

    cap_faces = []
    for r in range(n_rings):
        outer = ring_indices[r]
        inner = ring_indices[r + 1]
        for i in range(k):
            j = (i + 1) % k
            o0, o1 = outer[i], outer[j]
            i0, i1 = inner[i], inner[j]
            # Maintain exact edge orientation (o0 -> o1) on outer boundary!
            cap_faces.append([o0, o1, i1])
            cap_faces.append([o0, i1, i0])

    # Inner fan around center_id
    last_ring = ring_indices[-1]
    for i in range(k):
        j = (i + 1) % k
        cap_faces.append([last_ring[i], last_ring[j], center_id])

    return np.vstack(new_verts_list), np.asarray(cap_faces, dtype=np.int64)


def build_vertex_adjacency(nv: int, faces: np.ndarray) -> sp.csr_matrix:
    """Symmetric unweighted vertex adjacency matrix (zeros on diagonal)."""
    e = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]],
    ])
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    data = np.ones(len(rows), dtype=np.float64)
    A = sp.coo_matrix((data, (rows, cols)), shape=(nv, nv)).tocsr()
    A.data[:] = 1.0
    A.setdiag(0.0)
    A.eliminate_zeros()
    return A


def k_ring_neighbors(A: sp.csr_matrix, seed_mask: np.ndarray, k: int) -> np.ndarray:
    """Return boolean mask of vertices within k hops of seed_mask."""
    m = seed_mask.astype(np.float64)
    for _ in range(k):
        m = (m > 0) | ((A @ m) > 0)
        m = m.astype(np.float64)
    return m > 0


def _weighted_row_stochastic(A_sub: sp.csr_matrix, pts_sub: np.ndarray) -> sp.csr_matrix:
    """Build inverse-edge-length weighted averaging operator W (rows sum to 1)."""
    coo = A_sub.tocoo()
    dists = np.linalg.norm(pts_sub[coo.row] - pts_sub[coo.col], axis=1)
    # Cap extremely short edges gently to keep matrix well-conditioned
    med_d = max(float(np.median(dists)) if len(dists) else 1e-3, 1e-4)
    weights = 1.0 / np.maximum(dists, med_d * 0.2)
    Aw = sp.csr_matrix((weights, (coo.row, coo.col)), shape=A_sub.shape)
    deg = np.asarray(Aw.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / deg, 0.0)
    return sp.diags(inv_deg) @ Aw


def biharmonic_fair(
    verts: np.ndarray,
    faces: np.ndarray,
    free_mask: np.ndarray,
    context_rings: int = 8,
    laplacian_blend: float = 0.0,
) -> np.ndarray:
    """Solve sparse distance-weighted biharmonic fairing (L^2 x = 0) for free_mask vertices.

    Clamps surrounding healthy collar so both position and tangent slope match smoothly across seams.
    """
    free_idx = np.where(free_mask)[0]
    if len(free_idx) == 0:
        return verts

    nv = len(verts)
    A = build_vertex_adjacency(nv, faces)
    sub_mask = k_ring_neighbors(A, free_mask, context_rings)
    sub_idx = np.where(sub_mask)[0]

    A_sub = A[sub_idx][:, sub_idx].tocsr()
    pts_sub = verts[sub_idx].astype(np.float64)
    W = _weighted_row_stochastic(A_sub, pts_sub)
    L = sp.eye(len(sub_idx), format="csr") - W

    local_free = free_mask[sub_idx]
    f_pos = np.where(local_free)[0]
    c_pos = np.where(~local_free)[0]

    # Bilaplacian normal equations: min ||L x||^2
    B = (L.T @ L).tocsr()
    if laplacian_blend > 0.0:
        B = B + laplacian_blend * (L.T @ L).tocsr()

    B_ff = B[f_pos][:, f_pos].tocsc()
    B_fc = B[f_pos][:, c_pos].tocsr()
    x_c = pts_sub[c_pos]
    rhs = -(B_fc @ x_c)

    out = verts.copy()
    for axis in range(3):
        sol = spla.spsolve(B_ff, rhs[:, axis])
        out[sub_idx[f_pos], axis] = sol
    return out


def taubin_smooth_masked(
    verts: np.ndarray,
    faces: np.ndarray,
    mask: np.ndarray,
    iters: int = 4,
    lam: float = 0.45,
    mu: float = -0.47,
) -> np.ndarray:
    """Gentle non-shrinking distance-weighted Taubin smoothing strictly on vertices where mask==True."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return verts
    A = build_vertex_adjacency(len(verts), faces)
    sub_mask = k_ring_neighbors(A, mask, 2)
    sub_idx = np.where(sub_mask)[0]
    A_sub = A[sub_idx][:, sub_idx].tocsr()
    W = _weighted_row_stochastic(A_sub, verts[sub_idx].astype(np.float64))
    local_free = mask[sub_idx]

    x = verts[sub_idx].copy().astype(np.float64)
    for _ in range(iters):
        for w in (lam, mu):
            avg = W @ x
            x[local_free] = x[local_free] + w * (avg[local_free] - x[local_free])
    out = verts.copy()
    out[sub_idx[local_free]] = x[local_free]
    return out


def cut_and_cap_tail(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sever the curved hanging tail/fin on the back of the right thigh and cap/fair watertight."""
    print("[tail] Fitting healthy back-of-right-thigh surface...")
    # Sample healthy back-of-thigh collar surrounding tail root:
    # Right thigh back lies around x in [-0.055, +0.025], y in [0.35, 0.56].
    # Tail footprint is x in [-0.032, +0.028], y in [0.428, 0.512] (and hangs down to y=0.315 behind z<-0.05).
    # Sample back-most z in small (x, y) cells strictly outside tail footprint.
    collar_pts = []
    for x0 in np.arange(-0.050, 0.022, 0.004):
        for y0 in np.arange(0.365, 0.555, 0.005):
            # Exclude tail root footprint + hanging tail shadow
            if (-0.036 <= x0 <= 0.032) and (0.31 <= y0 <= 0.516):
                # Only allow top collar (y >= 0.516) or very low thigh (y <= 0.420 & z > -0.042)
                if y0 > 0.420:
                    continue
            s = verts[
                (verts[:, 0] >= x0) & (verts[:, 0] < x0 + 0.004)
                & (verts[:, 1] >= y0) & (verts[:, 1] < y0 + 0.005)
                & (verts[:, 2] < -0.005)
                & (verts[:, 2] > -0.050)
            ]
            if len(s) >= 2:
                # Take 10th percentile z (most posterior healthy surface point, avoiding craters/outliers)
                z_val = float(np.percentile(s[:, 2], 10))
                # Exclude inner-right-thigh concave craters or gaps that dip forward past -0.015
                if -0.048 <= z_val <= -0.015:
                    collar_pts.append([x0 + 0.002, y0 + 0.0025, z_val])

    # Also add healthy side points directly flanking the tail root vertically:
    for y0 in np.arange(0.425, 0.515, 0.005):
        for x0 in (-0.048, -0.044, -0.040, -0.036):
            s = verts[
                (verts[:, 0] >= x0) & (verts[:, 0] < x0 + 0.004)
                & (verts[:, 1] >= y0) & (verts[:, 1] < y0 + 0.005)
                & (verts[:, 2] < -0.015)
                & (verts[:, 2] > -0.048)
            ]
            if len(s) >= 2:
                z_val = float(np.percentile(s[:, 2], 10))
                if -0.046 <= z_val <= -0.020:
                    collar_pts.append([x0 + 0.002, y0 + 0.0025, z_val])

    collar = np.asarray(collar_pts, dtype=np.float64)
    print(f"[tail] Collected {len(collar)} healthy back-of-thigh collar samples")
    poly = fit_poly2(collar[:, 0], collar[:, 1], collar[:, 2], robust_iters=5)
    res = collar[:, 2] - eval_poly2(poly, collar[:, 0], collar[:, 1])
    print(f"[tail] Thigh surface fit RMS residual = {np.sqrt(np.mean(res**2))*1000:.2f} mm, max = {np.max(np.abs(res))*1000:.2f} mm")

    # Mark vertices strictly behind fitted thigh surface inside tail region.
    # Use a gentle margin (+0.0025 m = 2.5 mm posterior, or flush? Use -0.0005 behind surface
    # so the flared upper tail ridge & underside fillet are cleanly removed right into the thigh!).
    in_tail_box = (
        (verts[:, 0] > -0.042) & (verts[:, 0] < 0.036)
        & (verts[:, 1] > 0.300) & (verts[:, 1] < 0.520)
        & (verts[:, 2] < -0.012)
    )
    z_bg = eval_poly2(poly, verts[:, 0], verts[:, 1])
    # Slightly tight margin near top root so flat cap crest is completely removed
    top_taper = np.clip((verts[:, 1] - 0.495) / 0.020, 0.0, 1.0)
    cut_thresh = z_bg + 0.0008 + 0.0012 * top_taper
    # Also ensure we never bite into the curved thigh outside the tail's narrow X-band!
    # At y < 0.425 tail is completely detached (z < -0.055), so require z < -0.052 there!
    is_tail_hanging = (verts[:, 1] <= 0.428) & (verts[:, 2] < -0.050)
    # At y in [0.428, 0.516], tail root attaches around x in [-0.034, +0.029]
    in_root_x = (verts[:, 0] > -0.035) & (verts[:, 0] < 0.032)
    is_tail_root = (verts[:, 1] > 0.428) & (verts[:, 1] < 0.518) & in_root_x & (verts[:, 2] < cut_thresh)
    del_v = in_tail_box & (is_tail_hanging | is_tail_root)

    # Delete any face with at least 1 vertex in del_v
    drop_f = del_v[faces].any(axis=1)
    print(f"[tail] Dropping {int(drop_f.sum())} faces ({int(del_v.sum())} verts marked)")
    verts_c, faces_c, n_dropped_comps = keep_largest_component(verts, faces[~drop_f])
    verts_c, faces_c = remove_pinch_faces(verts_c, faces_c)

    loops = extract_boundary_loops(faces_c)
    print(f"[tail] Dropped {n_dropped_comps} disconnected tail chunk(s); boundary loops={len(loops)}, sizes={[len(l) for l in loops]}")

    # Track all cap vertices + immediate seam collar for biharmonic fairing
    nv_before = len(verts_c)
    all_new_v = []
    all_new_f = []
    loop_verts = set()
    cur_offset = nv_before
    for lp in loops:
        loop_verts.update(lp)
        nv_cap, f_cap = build_concentric_cap(verts_c, lp)
        # Shift vertex ids above nv_before properly
        shift = cur_offset - nv_before
        if shift > 0:
            f_cap = np.where(f_cap >= nv_before, f_cap + shift, f_cap)
        all_new_v.append(nv_cap)
        all_new_f.append(f_cap)
        cur_offset += len(nv_cap)

    verts_c = np.vstack([verts_c] + all_new_v)
    faces_c = np.vstack([faces_c] + all_new_f)

    # Initialize cap interior z onto the fitted smooth thigh surface so edge lengths match before fairing
    verts_c[nv_before:, 2] = eval_poly2(poly, verts_c[nv_before:, 0], verts_c[nv_before:, 1])

    free_mask = np.zeros(len(verts_c), dtype=bool)
    free_mask[nv_before:] = True
    # Wide 10-ring collar around the cut loop so the upper glute crest & inner thigh slope blend C1-invisibly
    seam_seed = np.zeros(len(verts_c), dtype=bool)
    for vid in loop_verts:
        seam_seed[vid] = True
    A = build_vertex_adjacency(len(verts_c), faces_c)
    seam_ring = k_ring_neighbors(A, seam_seed, 10)
    # Clamp strictly away from outer thigh crater (x < -0.036) and front of thigh (z > -0.020)
    seam_ring &= (
        (verts_c[:, 2] < -0.020)
        & (verts_c[:, 0] > -0.036)
        & (verts_c[:, 0] < 0.029)
        & (verts_c[:, 1] > 0.415)
        & (verts_c[:, 1] < 0.534)
    )
    free_mask |= seam_ring

    verts_c = biharmonic_fair(verts_c, faces_c, free_mask, context_rings=10)
    verts_c = taubin_smooth_masked(verts_c, faces_c, free_mask, iters=20, lam=0.45, mu=-0.47)
    # Re-fair once with updated geometry weights to eliminate any residual curvature ring
    verts_c = biharmonic_fair(verts_c, faces_c, free_mask, context_rings=8)
    verts_c = taubin_smooth_masked(verts_c, faces_c, free_mask, iters=10, lam=0.45, mu=-0.47)

    bnd, nm = edge_stats(faces_c)
    print(f"[tail] After cap+fair: verts={len(verts_c)}, faces={len(faces_c)}, boundary={bnd}, non_manifold={nm}")
    return verts_c, faces_c, {
        "dropped_faces": int(drop_f.sum()),
        "loops": [len(l) for l in loops],
        "cap_verts": int(len(verts_c) - nv_before),
        "boundary": bnd,
        "non_manifold": nm,
    }


def cut_and_cap_arm_bridges(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sever BOTH horizontal ladder bridge bars between left inner arm (+X) and torso flank, cap & fair."""
    print("[bridges] Fitting torso flank and inner-arm surfaces...")
    # 1. Fit healthy left torso outer flank x_torso(y, z) around y in [0.64, 0.745], z in [-0.035, +0.035]
    #    Strictly excluding the bridge bars and the blocky slab between y=0.665..0.742, z=-0.015..+0.015!
    torso_pts = []
    for y0 in np.arange(0.625, 0.755, 0.005):
        for z0 in np.arange(-0.032, 0.030, 0.005):
            # Exclude slab/bar band on torso side
            if (0.655 <= y0 <= 0.746) and (-0.018 <= z0 <= 0.016):
                continue
            s = verts[
                (verts[:, 1] >= y0) & (verts[:, 1] < y0 + 0.005)
                & (verts[:, 2] >= z0) & (verts[:, 2] < z0 + 0.005)
                & (verts[:, 0] > 0.105) & (verts[:, 0] < 0.150)
            ]
            if len(s) >= 2:
                x_val = float(np.percentile(s[:, 0], 90))
                if 0.115 <= x_val <= 0.146:
                    torso_pts.append([y0 + 0.0025, z0 + 0.0025, x_val])

    # Also add healthy mid-gap between lower and upper bar (y in [0.708, 0.720])?
    # Note: y=0.71 still has part of the blocky rectangular slab edge — excluding it keeps ribcage super smooth!
    torso_arr = np.asarray(torso_pts, dtype=np.float64)
    torso_poly = fit_poly2(torso_arr[:, 0], torso_arr[:, 1], torso_arr[:, 2], robust_iters=5)
    t_res = torso_arr[:, 2] - eval_poly2(torso_poly, torso_arr[:, 0], torso_arr[:, 1])
    print(f"[bridges] Torso flank samples={len(torso_arr)}, RMS={np.sqrt(np.mean(t_res**2))*1000:.2f} mm")

    # 2. Fit healthy inner-arm surface x_arm(y, z) around y in [0.650, 0.760], z in [-0.016, +0.024]
    arm_pts = []
    for y0 in np.arange(0.640, 0.765, 0.005):
        for z0 in np.arange(-0.014, 0.026, 0.005):
            # Exclude bar attachment footprints
            if (0.676 <= y0 <= 0.710) and (-0.014 <= z0 <= 0.016):
                continue
            if (0.719 <= y0 <= 0.745) and (-0.014 <= z0 <= 0.006):
                continue
            s = verts[
                (verts[:, 1] >= y0) & (verts[:, 1] < y0 + 0.005)
                & (verts[:, 2] >= z0) & (verts[:, 2] < z0 + 0.005)
                & (verts[:, 0] > 0.150) & (verts[:, 0] < 0.190)
            ]
            if len(s) >= 2:
                x_val = float(np.percentile(s[:, 0], 10))
                if 0.155 <= x_val <= 0.178:
                    arm_pts.append([y0 + 0.0025, z0 + 0.0025, x_val])

    arm_arr = np.asarray(arm_pts, dtype=np.float64)
    arm_poly = fit_poly2(arm_arr[:, 0], arm_arr[:, 1], arm_arr[:, 2], robust_iters=5)
    a_res = arm_arr[:, 2] - eval_poly2(arm_poly, arm_arr[:, 0], arm_arr[:, 1])
    print(f"[bridges] Inner-arm samples={len(arm_arr)}, RMS={np.sqrt(np.mean(a_res**2))*1000:.2f} mm")

    # Quick diagnostic print of fitted x_torso and x_arm across bar heights
    for yb in (0.670, 0.690, 0.712, 0.732, 0.745):
        xt = float(eval_poly2(torso_poly, np.array([yb]), np.array([0.0]))[0])
        xa = float(eval_poly2(arm_poly, np.array([yb]), np.array([0.0]))[0])
        print(f"  y={yb:.3f}, z=0.000: torso_x={xt:.4f}, arm_x={xa:.4f}, gap={(xa-xt)*1000:.1f} mm")

    # Cut BOTH bridge bars AND the flat vertical slab protruding off the torso flank (y in [0.660, 0.746]).
    # Be surgical on the Z range so we never bite into the front/back of the arm or torso ribcage.
    vy, vz, vx = verts[:, 1], verts[:, 2], verts[:, 0]
    x_t = eval_poly2(torso_poly, vy, vz)
    x_a = eval_poly2(arm_poly, vy, vz)

    # Lower bar + upper bar spanning region:
    # Keep slightly inside x_t (x_t - 0.001) on torso side and slightly into x_a (x_a + 0.001) on arm side
    in_lower = (vy > 0.674) & (vy < 0.712) & (vz > -0.015) & (vz < 0.017) & (vx > x_t - 0.0015) & (vx < x_a + 0.0015)
    in_upper = (vy > 0.718) & (vy < 0.746) & (vz > -0.014) & (vz < 0.008) & (vx > x_t - 0.0015) & (vx < x_a + 0.0015)
    # Also remove any slab overhang strictly between y=[0.666, 0.745] sticking out past torso flank into empty air (x < 0.156)
    in_torso_slab = (vy > 0.662) & (vy < 0.745) & (vz > -0.018) & (vz < 0.018) & (vx > x_t + 0.0005) & (vx < 0.158)

    del_v = in_lower | in_upper | in_torso_slab
    drop_f = del_v[faces].any(axis=1)
    print(f"[bridges] Dropping {int(drop_f.sum())} faces ({int(del_v.sum())} verts marked)")

    verts_c, faces_c, n_dropped_comps = keep_largest_component(verts, faces[~drop_f])
    verts_c, faces_c = remove_pinch_faces(verts_c, faces_c)

    loops = extract_boundary_loops(faces_c)
    print(f"[bridges] Dropped {n_dropped_comps} chunk(s); boundary loops={len(loops)}, sizes={[len(l) for l in loops]}")
    for i, lp in enumerate(loops):
        pts = verts_c[np.array(lp)]
        print(f"  loop {i}: n={len(lp)} x=[{pts[:,0].min():.4f},{pts[:,0].max():.4f}] y=[{pts[:,1].min():.4f},{pts[:,1].max():.4f}] z=[{pts[:,2].min():+.4f},{pts[:,2].max():+.4f}]")

    nv_before = len(verts_c)
    all_new_v = []
    all_new_f = []
    loop_verts = set()
    cur_offset = nv_before
    for lp in loops:
        loop_verts.update(lp)
        nv_cap, f_cap = build_concentric_cap(verts_c, lp)
        shift = cur_offset - nv_before
        if shift > 0:
            f_cap = np.where(f_cap >= nv_before, f_cap + shift, f_cap)
        all_new_v.append(nv_cap)
        all_new_f.append(f_cap)
        cur_offset += len(nv_cap)

    verts_c = np.vstack([verts_c] + all_new_v)
    faces_c = np.vstack([faces_c] + all_new_f)

    # Initialize torso-side and arm-side cap X onto fitted smooth surfaces before fairing
    cap_x = verts_c[nv_before:, 0]
    cap_y = verts_c[nv_before:, 1]
    cap_z = verts_c[nv_before:, 2]
    is_torso_cap = cap_x < 0.152
    verts_c[nv_before:, 0] = np.where(
        is_torso_cap,
        eval_poly2(torso_poly, cap_y, cap_z),
        eval_poly2(arm_poly, cap_y, cap_z),
    )

    # Fair ONLY the cap vertices + 6-ring seam border on torso & inner arm
    free_mask = np.zeros(len(verts_c), dtype=bool)
    free_mask[nv_before:] = True
    seam_seed = np.zeros(len(verts_c), dtype=bool)
    for vid in loop_verts:
        seam_seed[vid] = True
    A = build_vertex_adjacency(len(verts_c), faces_c)
    seam_ring = k_ring_neighbors(A, seam_seed, 6)
    seam_ring &= (verts_c[:, 1] > 0.650) & (verts_c[:, 1] < 0.752) & (verts_c[:, 2] > -0.028) & (verts_c[:, 2] < 0.026)
    free_mask |= seam_ring

    torso_free = free_mask & (verts_c[:, 0] < 0.152)
    arm_free = free_mask & (verts_c[:, 0] >= 0.152)

    verts_c = biharmonic_fair(verts_c, faces_c, torso_free, context_rings=8)
    verts_c = taubin_smooth_masked(verts_c, faces_c, torso_free, iters=12, lam=0.45, mu=-0.47)
    verts_c = biharmonic_fair(verts_c, faces_c, arm_free, context_rings=8)
    verts_c = taubin_smooth_masked(verts_c, faces_c, arm_free, iters=10, lam=0.45, mu=-0.47)

    # Smooth any remaining slight vertical slab ledge on the left torso flank (avoid front abs crease x <= 0.122)
    ledge_mask = (
        (verts_c[:, 0] > 0.122) & (verts_c[:, 0] < 0.150)
        & (verts_c[:, 1] > 0.654) & (verts_c[:, 1] < 0.748)
        & (verts_c[:, 2] > -0.026) & (verts_c[:, 2] < 0.022)
    )
    verts_c = taubin_smooth_masked(verts_c, faces_c, ledge_mask, iters=16, lam=0.43, mu=-0.45)

    bnd, nm = edge_stats(faces_c)
    print(f"[bridges] After cap+fair: verts={len(verts_c)}, faces={len(faces_c)}, boundary={bnd}, non_manifold={nm}")
    return verts_c, faces_c, {
        "dropped_faces": int(drop_f.sum()),
        "loops": [len(l) for l in loops],
        "cap_verts": int(len(verts_c) - nv_before),
        "boundary": bnd,
        "non_manifold": nm,
    }


_BLENDER_RENDER_SCRIPT = r"""
import sys, os
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
before_glb, after_glb, out_dir = argv[0], argv[1], argv[2]

def g2b(x, y, z):
    return (x, -z, y)

views = [
    ("front",       g2b(0.0,  0.56,  3.0), g2b(0.0,  0.56,  0.00), 1.24),
    ("right_90",    g2b(3.0,  0.56,  0.0), g2b(0.0,  0.56,  0.00), 1.24),
    ("back_180",    g2b(0.0,  0.56, -3.0), g2b(0.0,  0.56,  0.00), 1.24),
    ("left_270",    g2b(-3.0, 0.56,  0.0), g2b(0.0,  0.56,  0.00), 1.24),
    ("hip_side",    g2b(2.0,  0.45, -0.05), g2b(0.0, 0.45, -0.05), 0.36),
    ("hip_back",    g2b(0.0,  0.45, -2.0),  g2b(0.0, 0.45, -0.05), 0.36),
    ("arm_back",    g2b(0.14, 0.69, -2.0),  g2b(0.14, 0.69,  0.00), 0.28),
    ("arm_front",   g2b(0.14, 0.69,  2.0),  g2b(0.14, 0.69,  0.00), 0.28),
    ("hip_arm_34",  g2b(1.5,  0.60, -1.5),  g2b(0.10, 0.59, -0.04), 0.44),
    ("orb_front",   g2b(-0.26, 0.98, 2.0),  g2b(-0.26, 0.98, 0.02), 0.30),
]

for tag, glb_path in (("before", before_glb), ("after", after_glb)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    for o in bpy.context.scene.objects:
        if o.type == "MESH":
            for p in o.data.polygons:
                p.use_smooth = True

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.78, 0.78, 0.81)
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = "BOTH"
    scene.display.shading.cavity_ridge_factor = 1.2
    scene.display.shading.cavity_valley_factor = 1.2
    scene.display.shading.background_type = "WORLD"
    w = bpy.data.worlds.new("W")
    w.color = (0.11, 0.12, 0.15)
    scene.world = w

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.type = "ORTHO"
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.render.resolution_x = 520
    scene.render.resolution_y = 520
    scene.render.image_settings.file_format = "PNG"

    for name, loc, tgt, sc in views:
        cam_obj.location = Vector(loc)
        cam_obj.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        cam_data.ortho_scale = sc
        scene.render.filepath = os.path.join(out_dir, f"{tag}_{name}.png")
        bpy.ops.render.render(write_still=True)

print("DONE_RENDERS")
"""


def render_comparison(before_glb: Path, after_glb: Path, out_png: Path, header_text: str) -> None:
    """Render before/after 360° + close-up Workbench cavity clay comparison sheet."""
    views = [
        ("front", "Front 0°"),
        ("right_90", "Right (+X) 90°"),
        ("back_180", "Back 180°"),
        ("left_270", "Left (-X) 270°"),
        ("hip_side", "Close-up Hip/Tail Side"),
        ("hip_back", "Close-up Hip/Tail Back"),
        ("arm_back", "Close-up Arm Bridge Back"),
        ("arm_front", "Close-up Arm Bridge Front"),
        ("hip_arm_34", "Close-up Back 3/4 Hip/Arm"),
        ("orb_front", "Close-up Orb / Hand"),
    ]
    with tempfile.TemporaryDirectory(prefix="spot_cmp_") as td:
        script_path = Path(td) / "render_cmp.py"
        script_path.write_text(_BLENDER_RENDER_SCRIPT, encoding="utf-8")
        with blender_slot():
            subprocess.run(
                [
                    "xvfb-run", "-a", "blender",
                    "--background", "--factory-startup",
                    "--threads", "2",
                    "--python-exit-code", "1",
                    "--python", str(script_path),
                    "--", str(before_glb), str(after_glb), td,
                ],
                check=True,
            )

        tile = 420
        pair_w = tile * 2 + 6
        cols = 2
        rows = (len(views) + cols - 1) // cols
        hdr_h = 66
        sheet_w = cols * pair_w + (cols + 1) * 14
        sheet_h = hdr_h + rows * (tile + 34) + 18
        sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 20, 26))
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 12), "THE SPOT — BEFORE (left) vs AFTER (right) High-Poly Clay Comparison", fill=(242, 244, 248))
        draw.text((16, 36), header_text, fill=(170, 195, 225))

        for i, (key, title) in enumerate(views):
            r, c = divmod(i, cols)
            x0 = 14 + c * (pair_w + 14)
            y0 = hdr_h + r * (tile + 34)
            b_im = Image.open(Path(td) / f"before_{key}.png").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            a_im = Image.open(Path(td) / f"after_{key}.png").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            draw.rectangle([x0, y0, x0 + pair_w, y0 + 26], fill=(32, 36, 46))
            draw.text((x0 + 8, y0 + 6), f"{title}   |   BEFORE", fill=(240, 175, 165))
            draw.text((x0 + tile + 14, y0 + 6), "AFTER", fill=(155, 235, 175))
            sheet.paste(b_im, (x0, y0 + 28))
            sheet.paste(a_im, (x0 + tile + 6, y0 + 28))

        out_png.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(str(out_png))
        print(f"[cmp] Saved {out_png} ({sheet.size[0]}x{sheet.size[1]})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("/home/antigravity/spider_pipeline/originals/the_spot.glb"))
    parser.add_argument("--output", type=Path, default=Path("/home/antigravity/spider_pipeline/fixed_originals/the_spot.glb"))
    parser.add_argument("--comparison", type=Path, default=Path("/home/antigravity/spider_pipeline/fixed_originals/spot_fix_comparison.png"))
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()

    print(f"[load] {args.input}")
    mesh = trimesh.load(str(args.input), force="mesh")
    comps = sorted(mesh.split(only_watertight=False), key=lambda c: len(c.faces), reverse=True)
    print(f"[audit BEFORE] total_verts={len(mesh.vertices)}, total_faces={len(mesh.faces)}, comps={len(comps)}, wt={mesh.is_watertight}")
    for i, c in enumerate(comps):
        action = "KEEP (body)" if i == 0 else ("KEEP (floating orb)" if i == 1 else "DELETE (junk/shard)")
        print(
            f"  comp {i}: faces={len(c.faces):7d}, verts={len(c.vertices):6d}, wt={c.is_watertight}, "
            f"centroid={np.round(c.centroid, 4).tolist()}, bmin={np.round(c.bounds[0], 4).tolist()}, "
            f"bmax={np.round(c.bounds[1], 4).tolist()} -> {action}"
        )

    body = comps[0]
    orb = comps[1]

    bv = np.asarray(body.vertices, dtype=np.float64)
    bf = np.asarray(body.faces, dtype=np.int64)
    # Verify outward winding
    if body.volume < 0:
        bf = bf[:, [0, 2, 1]]

    # 1. Sever tail on back of right thigh, cap watertight, biharmonic fair
    bv, bf, tail_info = cut_and_cap_tail(bv, bf)

    # 2. Sever BOTH horizontal ladder bridge bars on left inner arm <-> torso flank, cap & fair
    bv, bf, bridge_info = cut_and_cap_arm_bridges(bv, bf)

    # Final body sanity check
    body_fixed = trimesh.Trimesh(vertices=bv, faces=bf, process=True)
    if body_fixed.volume < 0:
        body_fixed.invert()
    print(
        f"[body AFTER] verts={len(body_fixed.vertices)}, faces={len(body_fixed.faces)}, "
        f"wt={body_fixed.is_watertight}, vol={body_fixed.volume:.6f}, "
        f"bmin={np.round(body_fixed.bounds[0], 4).tolist()}, bmax={np.round(body_fixed.bounds[1], 4).tolist()}"
    )
    b_bnd, b_nm = edge_stats(np.asarray(body_fixed.faces, dtype=np.int64))
    assert body_fixed.is_watertight and b_bnd == 0 and b_nm == 0, f"Body not watertight: wt={body_fixed.is_watertight} bnd={b_bnd} nm={b_nm}"

    # Keep orb cleanly (verify watertight & outward winding)
    ov = np.asarray(orb.vertices, dtype=np.float64)
    of = np.asarray(orb.faces, dtype=np.int64)
    orb_fixed = trimesh.Trimesh(vertices=ov, faces=of, process=True)
    if orb_fixed.volume < 0:
        orb_fixed.invert()
    o_bnd, o_nm = edge_stats(np.asarray(orb_fixed.faces, dtype=np.int64))
    print(
        f"[orb AFTER]  verts={len(orb_fixed.vertices)}, faces={len(orb_fixed.faces)}, "
        f"wt={orb_fixed.is_watertight}, vol={orb_fixed.volume:.6f}, bnd={o_bnd}, nm={o_nm}"
    )
    assert orb_fixed.is_watertight and o_bnd == 0 and o_nm == 0, "Orb not watertight!"

    # Combine strictly the 2 components
    comb_v = np.vstack([body_fixed.vertices, orb_fixed.vertices])
    comb_f = np.vstack([body_fixed.faces, orb_fixed.faces + len(body_fixed.vertices)])
    # Ensure exact min_y == 0.0
    min_y = float(comb_v[:, 1].min())
    if abs(min_y) > 1e-6:
        comb_v[:, 1] -= min_y

    export_glb_pygltflib(args.input, comb_v, comb_f, args.output)
    print(f"[save] Wrote {args.output} ({args.output.stat().st_size / 1e6:.2f} MB)")

    # Independent reload verification
    chk = trimesh.load(str(args.output), force="mesh")
    chk_comps = sorted(chk.split(only_watertight=False), key=lambda c: len(c.faces), reverse=True)
    c_bnd, c_nm = edge_stats(np.asarray(chk.faces, dtype=np.int64))
    print(f"[audit AFTER] total_verts={len(chk.vertices)}, total_faces={len(chk.faces)}, comps={len(chk_comps)}, wt={chk.is_watertight}, bnd={c_bnd}, nm={c_nm}, min_y={chk.bounds[0,1]:.6f}")
    for i, c in enumerate(chk_comps):
        print(f"  comp {i}: faces={len(c.faces):7d}, verts={len(c.vertices):6d}, wt={c.is_watertight}, centroid={np.round(c.centroid, 4).tolist()}")
    assert len(chk_comps) == 2, f"Expected 2 comps, got {len(chk_comps)}"
    assert chk.is_watertight and c_bnd == 0 and c_nm == 0, "Combined mesh failed watertight check!"

    if not args.skip_render:
        hdr = (
            f"BEFORE: {len(mesh.faces):,} faces, {len(comps)} comps | "
            f"AFTER: {len(chk.faces):,} faces, {len(chk_comps)} comps (body + orb), "
            f"wt={chk.is_watertight}, bnd={c_bnd}, nm={c_nm} | "
            f"tail_drop={tail_info['dropped_faces']}f, bridge_drop={bridge_info['dropped_faces']}f"
        )
        render_comparison(args.input, args.output, args.comparison, hdr)


if __name__ == "__main__":
    main()
