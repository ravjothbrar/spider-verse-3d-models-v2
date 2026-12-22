#!/usr/bin/env python3
"""Prepare a high-poly raw GLB for procedural PBR painting and bake geometry buffers.

Upgraded watertight + smooth geometry pipeline:
1. Load high-poly mesh, drop non-finite/degenerate/duplicate faces, weld vertices by
   position (dist=1e-6), remove tiny disconnected junk components (<1500 tris on
   high-poly), repair any remaining non-manifold edges/verts or boundary holes.
2. Apply gentle volume-preserving Taubin smoothing (lam=0.5, mu=-0.52, default 7 iters)
   on the high-poly mesh BEFORE decimation to remove raw scan pitting while preserving
   silhouettes and sculpted facial/gear features.
3. Decimate to ~85,000 tris (default: Blender DECIMATE COLLAPSE; optional: pyfqmr)
   followed by strict Blender bmesh watertight repair: remove doubles, dissolve
   degenerate faces (never punching holes), drop detached micro-shards (<300 tris),
   resolve non-manifold edges/verts, fill all boundary holes until boundary_edges == 0,
   and recalculate outward normals.
4. Apply 2 gentle Taubin polish iterations on the low-poly mesh, guarantee positive
   signed volume per connected component, align min_y == 0.0 (shifting high-poly by
   the identical dy), recompute smooth vertex normals, and HARD ASSERT watertightness
   via trimesh (process=True welded by position) before AND after xatlas unwrap.
5. Unwrap cleanly with xatlas (default padding=8, margin=6 for zero UV seam bleed),
   rasterize UV maps, compute multi-scale Taubin relief from the cleaned high-poly,
   and bake smooth normal_high.png + ao.png from cleaned high-poly via Cycles CPU
   with adaptive sampling.

Usage:
    python prep_and_bake.py <char_name> <input_glb> <output_dir>
        [--target-tris 85000] [--res 2048]
        [--ao-samples 28] [--cage-extrusion 0.005] [--max-ray-distance 0.012]
        [--margin 6] [--padding 8]
        [--taubin-iters 7] [--taubin-lam 0.5] [--taubin-mu -0.52]
        [--lo-polish-iters 2] [--decimator blender|pyfqmr]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyfqmr
import pygltflib
import scipy.sparse as sp
import trimesh
import xatlas
from PIL import Image, ImageDraw
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

from blender_lock import run_blender


_BLENDER_REPAIR_DECIMATE_SCRIPT = r'''
import json
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np


def _build_obj_from_arrays(verts: np.ndarray, faces: np.ndarray, name: str) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name + "_Mesh")
    v_flat = np.ascontiguousarray(verts, dtype=np.float32).ravel()
    f_arr = np.ascontiguousarray(faces, dtype=np.int32)
    n_verts = int(verts.shape[0])
    n_faces = int(f_arr.shape[0])

    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", v_flat)
    mesh.loops.add(n_faces * 3)
    mesh.loops.foreach_set("vertex_index", f_arr.ravel())
    mesh.polygons.add(n_faces)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_faces * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_faces, 3, dtype=np.int32))
    mesh.validate(verbose=False)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _extract_arrays(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY", ngon_method="BEAUTY")
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    verts = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    faces = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int32)
    bm.free()
    return verts, faces


def _remove_duplicate_faces(bm: bmesh.types.BMesh) -> int:
    seen = set()
    dups = []
    for f in bm.faces:
        key = tuple(sorted(v.index for v in f.verts))
        if key in seen:
            dups.append(f)
        else:
            seen.add(key)
    if dups:
        bmesh.ops.delete(bm, geom=dups, context="FACES")
    return len(dups)


def _remove_loose_and_wire(bm: bmesh.types.BMesh) -> tuple[int, int]:
    wire_edges = [e for e in bm.edges if len(e.link_faces) == 0]
    if wire_edges:
        bmesh.ops.delete(bm, geom=wire_edges, context="EDGES")
    loose_verts = [v for v in bm.verts if len(v.link_faces) == 0 and len(v.link_edges) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
    return len(wire_edges), len(loose_verts)


def _remove_small_components(bm: bmesh.types.BMesh, min_comp_faces: int) -> int:
    visited = set()
    to_del = []
    for f in bm.faces:
        if f in visited:
            continue
        stack = [f]
        comp = []
        visited.add(f)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for v in cur.verts:
                for nf in v.link_faces:
                    if nf not in visited:
                        visited.add(nf)
                        stack.append(nf)
        if len(comp) < min_comp_faces:
            to_del.extend(comp)
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="FACES")
    return len(to_del)


def _resolve_non_manifold_edges(bm: bmesh.types.BMesh) -> int:
    to_del = set()
    bm.normal_update()
    for e in bm.edges:
        lf = [f for f in e.link_faces if f not in to_del and f.is_valid]
        if len(lf) <= 2:
            continue
        # Prefer the pair with the largest combined area and smooth normal agreement.
        best_pair = None
        best_score = -1.0
        for i in range(len(lf)):
            ai = max(lf[i].calc_area(), 0.0)
            ni = lf[i].normal
            for j in range(i + 1, len(lf)):
                aj = max(lf[j].calc_area(), 0.0)
                nj = lf[j].normal
                align = 0.5 + 0.5 * abs(ni.dot(nj))
                score = (ai + aj) * align
                if score > best_score:
                    best_score = score
                    best_pair = (lf[i], lf[j])
        keep = set(best_pair) if best_pair is not None else set(lf[:2])
        for f in lf:
            if f not in keep:
                to_del.add(f)
    if to_del:
        bmesh.ops.delete(bm, geom=list(to_del), context="FACES")
    return len(to_del)


def _resolve_non_manifold_verts(bm: bmesh.types.BMesh, offset_dist: float = 5e-5) -> int:
    # Split pinched vertices whose link_faces form multiple edge-connected fans.
    bm.verts.ensure_lookup_table()
    bm.normal_update()
    nm_verts = [v for v in bm.verts if v.is_valid and not v.is_manifold and len(v.link_faces) > 0]
    split_count = 0
    for v in nm_verts:
        if not v.is_valid:
            continue
        # Skip verts touching boundary or non-manifold edges (handled elsewhere).
        if any(len(e.link_faces) != 2 for e in v.link_edges):
            continue
        faces = list(v.link_faces)
        fans = []
        visited = set()
        for f in faces:
            if f in visited:
                continue
            stack = [f]
            fan = []
            visited.add(f)
            while stack:
                cur = stack.pop()
                fan.append(cur)
                for e in cur.edges:
                    if v not in e.verts:
                        continue
                    for nf in e.link_faces:
                        if nf in faces and nf not in visited:
                            visited.add(nf)
                            stack.append(nf)
            fans.append(fan)
        if len(fans) <= 1:
            continue
        # Keep the largest fan on v; split smaller fans to nudged vertex copies so
        # position-welding in trimesh does not re-pinch the vertex into a bowtie.
        fans.sort(key=len, reverse=True)
        for fan in fans[1:]:
            avg_n = sum((f.normal for f in fan), start=bm.verts[0].normal * 0.0)
            if avg_n.length > 1e-8:
                avg_n.normalize()
            else:
                avg_n = v.normal.copy()
            new_co = v.co + avg_n * offset_dist
            nv = bm.verts.new(new_co)
            for f in fan:
                if not f.is_valid:
                    continue
                loop_verts = [nv if lv == v else lv for lv in f.verts]
                try:
                    bm.faces.new(loop_verts)
                except ValueError:
                    pass
                bm.faces.remove(f)
            split_count += 1
    return split_count


def _fill_all_holes(bm: bmesh.types.BMesh) -> int:
    bnd_edges = [e for e in bm.edges if e.is_boundary]
    if not bnd_edges:
        return 0
    before = len(bnd_edges)
    # Try holes_fill with sides=0 (arbitrary loop lengths).
    bmesh.ops.holes_fill(bm, edges=bnd_edges, sides=0)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3],
                          quad_method="BEAUTY", ngon_method="BEAUTY")

    # Fallback: trace simple boundary loops and fill via edgeloop_fill / fan cap.
    rem = [e for e in bm.edges if e.is_boundary]
    if rem:
        bmesh.ops.edgeloop_fill(bm, edges=rem, mat_nr=0, use_smooth=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3],
                              quad_method="BEAUTY", ngon_method="BEAUTY")

    rem = [e for e in bm.edges if e.is_boundary]
    if rem:
        adj = {}
        for e in rem:
            a, b = e.verts[0], e.verts[1]
            adj.setdefault(a, []).append((e, b))
            adj.setdefault(b, []).append((e, a))
        used_edges = set()
        for e in rem:
            if e in used_edges:
                continue
            loop_verts = [e.verts[0], e.verts[1]]
            used_edges.add(e)
            cur = e.verts[1]
            start = e.verts[0]
            for _ in range(len(rem) + 2):
                nxt = None
                for ce, nv in adj.get(cur, ()):
                    if ce not in used_edges:
                        nxt = (ce, nv)
                        break
                if nxt is None:
                    break
                ce, nv = nxt
                used_edges.add(ce)
                if nv == start:
                    break
                loop_verts.append(nv)
                cur = nv
            if len(loop_verts) >= 3:
                center_co = sum((lv.co for lv in loop_verts), start=loop_verts[0].co * 0.0) / len(loop_verts)
                cv = bm.verts.new(center_co)
                for i in range(len(loop_verts)):
                    a = loop_verts[i]
                    b = loop_verts[(i + 1) % len(loop_verts)]
                    try:
                        bm.faces.new((a, b, cv))
                    except ValueError:
                        pass

    after = sum(1 for e in bm.edges if e.is_boundary)
    return max(0, before - after)


def _topo_counts(bm: bmesh.types.BMesh) -> dict:
    bnd = sum(1 for e in bm.edges if e.is_boundary)
    nm_e = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    nm_v = sum(1 for v in bm.verts if not v.is_manifold)
    zero_f = sum(1 for f in bm.faces if f.calc_area() <= 1e-13)
    return {
        "verts": len(bm.verts),
        "faces": len(bm.faces),
        "bnd": bnd,
        "nm_e": nm_e,
        "nm_v": nm_v,
        "zero_f": zero_f,
    }


def _repair_mesh_object(
    obj: bpy.types.Object,
    min_comp_faces: int,
    weld_dist: float = 1e-6,
    max_iters: int = 12,
    skip_comp_bfs: bool = False,
) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    stats = {}

    for it in range(1, max_iters + 1):
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld_dist)
        bmesh.ops.dissolve_degenerate(bm, dist=weld_dist, edges=bm.edges)
        bm.verts.index_update()
        n_dup = _remove_duplicate_faces(bm)
        n_nm_e = _resolve_non_manifold_edges(bm)
        n_filled = _fill_all_holes(bm)
        n_del_comp = 0 if skip_comp_bfs else _remove_small_components(bm, min_comp_faces)
        n_nm_v = _resolve_non_manifold_verts(bm)
        n_wire, n_loose = _remove_loose_and_wire(bm)

        # Final degenerate dissolve only if holes/splits produced zero-area triangles.
        zero_now = sum(1 for f in bm.faces if f.calc_area() <= 1e-13)
        if zero_now > 0:
            bmesh.ops.dissolve_degenerate(bm, dist=max(weld_dist, 1e-5), edges=bm.edges)
            n_filled += _fill_all_holes(bm)
            if not skip_comp_bfs:
                n_del_comp += _remove_small_components(bm, min_comp_faces)
            _remove_loose_and_wire(bm)

        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3],
                              quad_method="BEAUTY", ngon_method="BEAUTY")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        stats = _topo_counts(bm)
        print(
            f"[repair] iter={it} v={stats['verts']} f={stats['faces']} "
            f"bnd={stats['bnd']} nm_e={stats['nm_e']} nm_v={stats['nm_v']} zero_f={stats['zero_f']} "
            f"(dup={n_dup} del_nm={n_nm_e} fill={n_filled} del_comp={n_del_comp} split_v={n_nm_v} wire={n_wire} loose={n_loose})"
        )
        if (
            stats["bnd"] == 0
            and stats["nm_e"] == 0
            and stats["nm_v"] == 0
            and stats["zero_f"] == 0
            and n_del_comp == 0
        ):
            break

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return stats


def main() -> None:
    argv = sys.argv
    args = argv[argv.index("--") + 1 :]
    cfg = json.loads(args[0])

    mode = cfg["mode"]
    in_npz = Path(cfg["in_npz"])
    out_npz = Path(cfg["out_npz"])
    weld_dist = float(cfg.get("weld_dist", 1e-6))
    min_comp_faces = int(cfg["min_comp_faces"])
    target_tris = int(cfg.get("target_tris", 85000))

    t0 = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = np.load(str(in_npz))
    verts = data["verts"]
    faces = data["faces"]
    obj = _build_obj_from_arrays(verts, faces, "MeshWork")
    print(f"[blender-{mode}] Loaded {len(obj.data.vertices):,} verts, {len(obj.data.polygons):,} tris in {time.monotonic()-t0:.2f}s")

    if mode == "repair_only":
        _repair_mesh_object(obj, min_comp_faces=min_comp_faces, weld_dist=weld_dist, skip_comp_bfs=True)
    elif mode == "decimate_and_repair":
        n_tris = len(obj.data.polygons)
        if n_tris > target_tris:
            mod = obj.modifiers.new("DecimateCollapse", "DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = float(target_tris) / float(n_tris)
            mod.use_collapse_triangulate = True
            mod.use_symmetry = False
            bpy.context.view_layer.objects.active = obj
            obj.select_set(True)
            t_d0 = time.monotonic()
            bpy.ops.object.modifier_apply(modifier=mod.name)
            print(
                f"[blender-{mode}] DECIMATE COLLAPSE -> {len(obj.data.vertices):,} verts, "
                f"{len(obj.data.polygons):,} tris in {time.monotonic()-t_d0:.2f}s"
            )
        _repair_mesh_object(obj, min_comp_faces=min_comp_faces, weld_dist=weld_dist, skip_comp_bfs=False)
    elif mode == "repair_lowpoly":
        _repair_mesh_object(obj, min_comp_faces=min_comp_faces, weld_dist=weld_dist, skip_comp_bfs=False)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    out_v, out_f = _extract_arrays(obj)
    np.savez(str(out_npz), verts=out_v, faces=out_f)
    print(f"[blender-{mode}] Saved {out_v.shape[0]:,} verts, {out_f.shape[0]:,} tris in {time.monotonic()-t0:.2f}s total")


if __name__ == "__main__":
    main()
'''


class _UnionFind:
    __slots__ = ("parent",)

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _compact_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if faces.shape[0] == 0:
        return verts[:0].copy(), faces[:0].copy()
    used = np.zeros(verts.shape[0], dtype=bool)
    used[faces.ravel()] = True
    remap = np.full(verts.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()), dtype=np.int64)
    return verts[used], remap[faces]


def _drop_bad_and_duplicate_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    min_area2: float = 1e-14,
) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if f.shape[0] == 0:
        return v, f

    finite_v = np.isfinite(v).all(axis=1)
    valid = (
        finite_v[f[:, 0]]
        & finite_v[f[:, 1]]
        & finite_v[f[:, 2]]
        & (f[:, 0] != f[:, 1])
        & (f[:, 1] != f[:, 2])
        & (f[:, 2] != f[:, 0])
    )
    f = f[valid]
    if f.shape[0] > 0:
        e1 = v[f[:, 1]] - v[f[:, 0]]
        e2 = v[f[:, 2]] - v[f[:, 0]]
        area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
        f = f[area2 > min_area2]

    if f.shape[0] > 0:
        f_sorted = np.sort(f, axis=1)
        # Keep first occurrence of each unordered triangle triple.
        _, uniq_idx = np.unique(f_sorted, axis=0, return_index=True)
        uniq_idx.sort()
        f = f[uniq_idx]

    return _compact_mesh(v, f)


def _weld_by_position(
    verts: np.ndarray,
    faces: np.ndarray,
    dist: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, int]:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tree = cKDTree(v)
    pairs = tree.query_pairs(r=float(dist), output_type="ndarray")
    if pairs.shape[0] == 0:
        v_c, f_c = _drop_bad_and_duplicate_faces(v, f)
        return v_c, f_c, 0

    involved = np.unique(pairs.ravel())
    local_idx = {int(vid): i for i, vid in enumerate(involved)}
    uf = _UnionFind(len(involved))
    for a, b in pairs:
        uf.union(local_idx[int(a)], local_idx[int(b)])

    # Map each vertex in a merged cluster to its lowest vertex index and average position.
    v_remap = np.arange(v.shape[0], dtype=np.int64)
    clusters: dict[int, list[int]] = {}
    for i, vid in enumerate(involved):
        r = uf.find(i)
        clusters.setdefault(r, []).append(int(vid))

    v_out = v.copy()
    merged_count = 0
    for members in clusters.values():
        if len(members) <= 1:
            continue
        root = min(members)
        v_out[root] = v[members].mean(axis=0)
        for m in members:
            v_remap[m] = root
        merged_count += len(members) - 1

    f_out = v_remap[f]
    v_c, f_c = _drop_bad_and_duplicate_faces(v_out, f_out)
    return v_c, f_c, merged_count


def _component_labels(num_verts: int, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (face_labels, comp_face_counts) using shared-vertex connectivity."""
    f = np.asarray(faces, dtype=np.int64)
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    ones = np.ones(rows.shape[0], dtype=np.uint8)
    adj = sp.coo_matrix((ones, (rows, cols)), shape=(num_verts, num_verts), dtype=np.uint8).tocsr()
    _, v_labels = connected_components(adj, directed=False)
    f_labels = v_labels[i0]
    counts = np.bincount(f_labels)
    return f_labels, counts


def _filter_small_components(
    verts: np.ndarray,
    faces: np.ndarray,
    min_faces: int,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    if faces.shape[0] == 0:
        return verts, faces, [], []
    f_labels, counts = _component_labels(verts.shape[0], faces)
    keep_mask = counts[f_labels] >= int(min_faces)
    kept_sizes = sorted([int(c) for c in counts if c >= int(min_faces)], reverse=True)
    dropped_sizes = sorted([int(c) for c in counts if 0 < c < int(min_faces)], reverse=True)
    if not keep_mask.all():
        verts, faces = _compact_mesh(verts, faces[keep_mask])
    return verts, faces, kept_sizes, dropped_sizes


def _edge_stats(faces: np.ndarray) -> tuple[int, int]:
    """Return (boundary_edges, non_manifold_edges) for undirected edges."""
    f = np.asarray(faces, dtype=np.int64)
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    edges = np.vstack([e01, e12, e20])
    # Encode undirected edge as single int64 key when safe (faster than unique axis=0).
    max_v = int(f.max()) + 1 if f.size else 1
    if max_v < (1 << 31):
        keys = edges[:, 0] * max_v + edges[:, 1]
        _, counts = np.unique(keys, return_counts=True)
    else:
        _, counts = np.unique(edges, axis=0, return_counts=True)
    bnd = int((counts == 1).sum())
    nm = int((counts > 2).sum())
    return bnd, nm


def _ensure_outward_winding_per_component(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, int]:
    """Flip any closed connected component whose signed volume is negative."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).copy()
    f_labels, counts = _component_labels(v.shape[0], f)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    tet_vol = np.sum(np.cross(v0, v1) * v2, axis=1) / 6.0
    comp_vols = np.bincount(f_labels, weights=tet_vol, minlength=len(counts))
    flipped_comps = 0
    for cid, vol in enumerate(comp_vols):
        if counts[cid] > 0 and vol < -1e-9:
            mask = f_labels == cid
            f[mask] = f[mask][:, [0, 2, 1]]
            flipped_comps += 1
    return f, flipped_comps


def _build_uniform_adjacency(num_verts: int, faces: np.ndarray) -> sp.csr_matrix:
    f = faces.astype(np.int64)
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    ones = np.ones(rows.shape[0], dtype=np.float32)
    adj = sp.coo_matrix((ones, (rows, cols)), shape=(num_verts, num_verts), dtype=np.float32).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0.0, 1.0 / deg, 0.0).astype(np.float32)
    return sp.diags(inv_deg).dot(adj).tocsr()


def _taubin_smooth(
    verts: np.ndarray,
    faces: np.ndarray,
    iters: int,
    lam: float = 0.5,
    mu: float = -0.52,
) -> np.ndarray:
    if iters <= 0 or faces.shape[0] == 0:
        return np.asarray(verts, dtype=np.float64).copy()
    v_cur = np.asarray(verts, dtype=np.float32).copy()
    W = _build_uniform_adjacency(v_cur.shape[0], faces)
    lam32 = np.float32(lam)
    mu32 = np.float32(mu)
    for _ in range(int(iters)):
        avg = W.dot(v_cur)
        v_cur = v_cur + lam32 * (avg - v_cur)
        avg = W.dot(v_cur)
        v_cur = v_cur + mu32 * (avg - v_cur)
    if not np.isfinite(v_cur).all():
        raise RuntimeError("Taubin smoothing produced non-finite vertices!")
    return v_cur.astype(np.float64)


def _compute_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = verts.astype(np.float64)
    f = faces.astype(np.int64)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    lengths = np.linalg.norm(vn, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    vn = vn / safe
    bad = lengths[:, 0] <= 1e-12
    vn[bad] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return vn.astype(np.float32)


def _run_blender_mesh_op(
    mode: str,
    verts: np.ndarray,
    faces: np.ndarray,
    min_comp_faces: int,
    target_tris: int = 85000,
    weld_dist: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix=f"blender_{mode}_") as td:
        td_path = Path(td)
        script_path = td_path / "op.py"
        in_npz = td_path / "in.npz"
        out_npz = td_path / "out.npz"
        script_path.write_text(_BLENDER_REPAIR_DECIMATE_SCRIPT)
        np.savez(
            str(in_npz),
            verts=np.asarray(verts, dtype=np.float64),
            faces=np.asarray(faces, dtype=np.int32),
        )
        cfg = {
            "mode": mode,
            "in_npz": str(in_npz),
            "out_npz": str(out_npz),
            "min_comp_faces": int(min_comp_faces),
            "target_tris": int(target_tris),
            "weld_dist": float(weld_dist),
        }
        run_blender(script_path, [json.dumps(cfg)], threads=2, check=True)
        out = np.load(str(out_npz))
        return np.asarray(out["verts"], dtype=np.float64), np.asarray(out["faces"], dtype=np.int64)


def _assert_watertight_trimesh(
    label: str,
    verts: np.ndarray,
    faces: np.ndarray,
    min_comp_faces: int,
    max_abs_min_y: float = 1e-4,
    glb_path: Path | None = None,
) -> dict:
    """Hard assert watertight, manifold, shard-free, ground-aligned topology via trimesh."""
    if glb_path is not None:
        m = trimesh.load(str(glb_path), force="mesh", process=True)
        if not isinstance(m, trimesh.Trimesh):
            raise AssertionError(f"[{label}] Expected Trimesh from {glb_path}, got {type(m)}")
    else:
        m = trimesh.Trimesh(
            vertices=np.asarray(verts, dtype=np.float32),
            faces=np.asarray(faces, dtype=np.int64),
            process=True,
        )

    v_w = np.asarray(m.vertices, dtype=np.float64)
    f_w = np.asarray(m.faces, dtype=np.int64)
    bnd, nm = _edge_stats(f_w)
    comps = m.split(only_watertight=False)
    comp_sizes = sorted([int(len(c.faces)) for c in comps], reverse=True)
    min_comp = comp_sizes[-1] if comp_sizes else 0
    min_y = float(v_w[:, 1].min())
    wt = bool(m.is_watertight)
    wc = bool(m.is_winding_consistent)
    stats = {
        "verts": int(v_w.shape[0]),
        "faces": int(f_w.shape[0]),
        "is_watertight": wt,
        "is_winding_consistent": wc,
        "boundary_edges": bnd,
        "non_manifold_edges": nm,
        "num_components": len(comp_sizes),
        "component_faces": comp_sizes,
        "min_comp_faces": min_comp,
        "min_y": round(min_y, 6),
    }
    print(f"[assert:{label}] {json.dumps(stats)}")
    errs = []
    if not np.isfinite(v_w).all():
        errs.append("non-finite vertices")
    if bnd != 0:
        errs.append(f"boundary_edges={bnd} != 0")
    if nm != 0:
        errs.append(f"non_manifold_edges={nm} != 0")
    if not wt:
        errs.append("is_watertight=False")
    if not wc:
        errs.append("is_winding_consistent=False")
    if min_comp < int(min_comp_faces):
        errs.append(f"min_comp_faces={min_comp} < {min_comp_faces}")
    if abs(min_y) > float(max_abs_min_y):
        errs.append(f"abs(min_y)={abs(min_y):.6f} > {max_abs_min_y}")
    if errs:
        raise AssertionError(f"[{label}] HARD WATERIGHTNESS ASSERT FAILED: {'; '.join(errs)} | {stats}")
    return stats


def _load_clean_and_smooth_highpoly(
    input_glb: Path,
    weld_dist: float,
    min_hi_comp_faces: int,
    taubin_iters: int,
    taubin_lam: float,
    taubin_mu: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    mesh = trimesh.load(str(input_glb), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Expected Trimesh from {input_glb}, got {type(mesh)}")

    v_raw = np.asarray(mesh.vertices, dtype=np.float64)
    f_raw = np.asarray(mesh.faces, dtype=np.int64)
    v, f = _drop_bad_and_duplicate_faces(v_raw, f_raw)
    v, f, welded_n = _weld_by_position(v, f, dist=weld_dist)
    v, f, kept_hi, dropped_hi = _filter_small_components(v, f, min_faces=min_hi_comp_faces)
    bnd, nm = _edge_stats(f)
    print(
        f"[high] Loaded {v_raw.shape[0]:,}v/{f_raw.shape[0]:,}f -> welded={welded_n}, "
        f"kept_comps={kept_hi}, dropped_comps={dropped_hi}, bnd={bnd}, nm={nm}"
    )

    hi_repaired = False
    if bnd > 0 or nm > 0:
        print(f"[high] Running Blender high-poly repair (bnd={bnd}, nm={nm})...")
        v, f = _run_blender_mesh_op(
            mode="repair_only",
            verts=v,
            faces=f,
            min_comp_faces=min_hi_comp_faces,
            weld_dist=weld_dist,
        )
        v, f = _drop_bad_and_duplicate_faces(v, f)
        v, f, kept_hi, extra_drop = _filter_small_components(v, f, min_faces=min_hi_comp_faces)
        dropped_hi.extend(extra_drop)
        hi_repaired = True

    f, flipped_hi = _ensure_outward_winding_per_component(v, f)
    if taubin_iters > 0:
        v = _taubin_smooth(v, f, iters=taubin_iters, lam=taubin_lam, mu=taubin_mu)
    v[:, 1] -= float(v[:, 1].min())
    bnd_post, nm_post = _edge_stats(f)
    info = {
        "raw_verts": int(v_raw.shape[0]),
        "raw_tris": int(f_raw.shape[0]),
        "welded_verts": int(welded_n),
        "kept_components": kept_hi,
        "dropped_components": dropped_hi,
        "hi_repaired": hi_repaired,
        "hi_flipped_components": int(flipped_hi),
        "hi_bnd_post": bnd_post,
        "hi_nm_post": nm_post,
        "taubin_iters": int(taubin_iters),
        "taubin_lam": float(taubin_lam),
        "taubin_mu": float(taubin_mu),
    }
    return v, f, info


def _decimate_and_repair_lowpoly(
    v_hi: np.ndarray,
    f_hi: np.ndarray,
    target_tris: int,
    min_lo_comp_faces: int,
    lo_polish_iters: int,
    taubin_lam: float,
    taubin_mu: float,
    decimator: str,
    weld_dist: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (v_lo32, f_lo32, n_lo32, v_hi_shifted) with min_y == 0.0 aligned."""
    if decimator == "pyfqmr" and f_hi.shape[0] > target_tris:
        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(v_hi.astype(np.float64), f_hi.astype(np.int32))
        simplifier.simplify_mesh(
            target_count=int(target_tris),
            aggressiveness=5,
            preserve_border=True,
            verbose=False,
        )
        v_out, f_out, _ = simplifier.getMesh()
        v_lo, f_lo = _run_blender_mesh_op(
            mode="repair_lowpoly",
            verts=np.asarray(v_out, dtype=np.float64),
            faces=np.asarray(f_out, dtype=np.int64),
            min_comp_faces=min_lo_comp_faces,
            weld_dist=weld_dist,
        )
    else:
        v_lo, f_lo = _run_blender_mesh_op(
            mode="decimate_and_repair",
            verts=v_hi,
            faces=f_hi,
            min_comp_faces=min_lo_comp_faces,
            target_tris=target_tris,
            weld_dist=weld_dist,
        )

    v_lo, f_lo = _drop_bad_and_duplicate_faces(v_lo, f_lo)
    v_lo, f_lo, kept_lo, dropped_lo = _filter_small_components(v_lo, f_lo, min_faces=min_lo_comp_faces)
    if dropped_lo:
        print(f"[low] Dropped residual micro-shards post-repair: {dropped_lo}")
    print(f"[low] Kept components post-repair: {kept_lo}")

    if lo_polish_iters > 0:
        v_lo = _taubin_smooth(v_lo, f_lo, iters=lo_polish_iters, lam=taubin_lam, mu=taubin_mu)

    f_lo, flipped_lo = _ensure_outward_winding_per_component(v_lo, f_lo)
    if flipped_lo:
        print(f"[low] Flipped {flipped_lo} inward-wound component(s) to positive signed volume")

    # Align low-poly ground to exact Y=0.0 and shift high-poly identically for zero drift.
    dy = float(v_lo[:, 1].min())
    v_lo[:, 1] -= dy
    v_hi_shifted = v_hi.copy()
    v_hi_shifted[:, 1] -= dy

    v_lo32 = v_lo.astype(np.float32)
    f_lo32 = f_lo.astype(np.int32)
    # Verify float32 precision did not introduce min_y drift.
    dy32 = float(v_lo32[:, 1].min())
    if dy32 != 0.0:
        v_lo32[:, 1] -= np.float32(dy32)
        v_hi_shifted[:, 1] -= dy32

    n_lo32 = _compute_smooth_normals(v_lo32, f_lo32)
    return v_lo32, f_lo32, n_lo32, v_hi_shifted


def _unwrap_xatlas(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    res: int,
    padding: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    atlas = xatlas.Atlas()
    atlas.add_mesh(verts.astype(np.float32), faces.astype(np.uint32))

    chart_opts = xatlas.ChartOptions()
    chart_opts.max_iterations = 2
    chart_opts.normal_deviation_weight = 2.0
    chart_opts.roundness_weight = 0.01
    chart_opts.straightness_weight = 6.0
    chart_opts.normal_seam_weight = 4.0
    chart_opts.texture_seam_weight = 0.5
    chart_opts.max_cost = 2.0

    pack_opts = xatlas.PackOptions()
    pack_opts.resolution = int(res)
    pack_opts.padding = int(padding)
    pack_opts.bilinear = True
    pack_opts.blockAlign = False
    pack_opts.bruteForce = False
    pack_opts.rotate_charts = True
    pack_opts.rotate_charts_to_axis = True

    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
    vmapping, indices, uvs = atlas[0]
    vmapping = np.asarray(vmapping, dtype=np.int64)
    f_uv = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    uvs = np.asarray(uvs, dtype=np.float32)

    # Normalize only if xatlas ever returned pixel coords instead of [0, 1].
    if uvs.max() > 1.05:
        uvs = uvs / float(res)
    uvs = np.clip(uvs, 0.0, 1.0).astype(np.float32)

    v_uv = verts[vmapping].astype(np.float32)
    n_uv = normals[vmapping].astype(np.float32)
    return v_uv, n_uv, uvs, f_uv


def _write_glb(
    out_path: Path,
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None = None,
    mesh_name: str = "CharacterMesh",
) -> None:
    """Write a clean glTF 2.0 binary with POSITION, NORMAL, and optional TEXCOORD_0."""
    v32 = np.ascontiguousarray(verts, dtype=np.float32)
    n32 = np.ascontiguousarray(normals, dtype=np.float32)
    idx_arr = np.ascontiguousarray(faces.ravel(), dtype=np.uint32)

    chunks = [v32.tobytes(), n32.tobytes()]
    attrs_kwargs = {"POSITION": 0, "NORMAL": 1}
    buffer_views = []
    accessors = []

    if uvs is not None:
        uv32 = np.ascontiguousarray(uvs, dtype=np.float32)
        chunks.append(uv32.tobytes())
        attrs_kwargs["TEXCOORD_0"] = 2
        idx_acc_idx = 3
    else:
        idx_acc_idx = 2

    chunks.append(idx_arr.tobytes())

    offsets = []
    cur = 0
    for c in chunks:
        offsets.append(cur)
        cur += len(c)
    blob = b"".join(chunks)

    buffer_views.append(
        pygltflib.BufferView(buffer=0, byteOffset=offsets[0], byteLength=len(chunks[0]), target=pygltflib.ARRAY_BUFFER)
    )
    accessors.append(
        pygltflib.Accessor(
            bufferView=0,
            componentType=pygltflib.FLOAT,
            count=int(v32.shape[0]),
            type=pygltflib.VEC3,
            min=v32.min(axis=0).astype(float).tolist(),
            max=v32.max(axis=0).astype(float).tolist(),
        )
    )
    buffer_views.append(
        pygltflib.BufferView(buffer=0, byteOffset=offsets[1], byteLength=len(chunks[1]), target=pygltflib.ARRAY_BUFFER)
    )
    accessors.append(
        pygltflib.Accessor(
            bufferView=1,
            componentType=pygltflib.FLOAT,
            count=int(n32.shape[0]),
            type=pygltflib.VEC3,
            min=n32.min(axis=0).astype(float).tolist(),
            max=n32.max(axis=0).astype(float).tolist(),
        )
    )
    if uvs is not None:
        uv32 = np.ascontiguousarray(uvs, dtype=np.float32)
        buffer_views.append(
            pygltflib.BufferView(buffer=0, byteOffset=offsets[2], byteLength=len(chunks[2]), target=pygltflib.ARRAY_BUFFER)
        )
        accessors.append(
            pygltflib.Accessor(
                bufferView=2,
                componentType=pygltflib.FLOAT,
                count=int(uv32.shape[0]),
                type=pygltflib.VEC2,
                min=uv32.min(axis=0).astype(float).tolist(),
                max=uv32.max(axis=0).astype(float).tolist(),
            )
        )
    buffer_views.append(
        pygltflib.BufferView(
            buffer=0,
            byteOffset=offsets[idx_acc_idx],
            byteLength=len(chunks[idx_acc_idx]),
            target=pygltflib.ELEMENT_ARRAY_BUFFER,
        )
    )
    accessors.append(
        pygltflib.Accessor(
            bufferView=idx_acc_idx,
            componentType=pygltflib.UNSIGNED_INT,
            count=int(idx_arr.shape[0]),
            type=pygltflib.SCALAR,
            min=[int(idx_arr.min())],
            max=[int(idx_arr.max())],
        )
    )

    gltf = pygltflib.GLTF2(
        asset=pygltflib.Asset(version="2.0", generator="spider_pipeline/prep_and_bake.py"),
        buffers=[pygltflib.Buffer(byteLength=len(blob))],
        bufferViews=buffer_views,
        accessors=accessors,
        meshes=[
            pygltflib.Mesh(
                name=mesh_name,
                primitives=[
                    pygltflib.Primitive(
                        attributes=pygltflib.Attributes(**attrs_kwargs),
                        indices=idx_acc_idx,
                    )
                ],
            )
        ],
        nodes=[pygltflib.Node(name="Character", mesh=0)],
        scenes=[pygltflib.Scene(nodes=[0])],
        scene=0,
    )
    gltf.set_binary_blob(blob)
    gltf.save_binary(str(out_path))


def _ensure_raster_so() -> Path:
    src = LIB_DIR / "_uv_raster.cpp"
    so = LIB_DIR / "libuv_raster.so"
    if not so.exists() or src.stat().st_mtime > so.stat().st_mtime:
        subprocess.run(
            ["g++", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)],
            check=True,
        )
    return so


def _rasterize_uv_maps(
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    res: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    so_path = _ensure_raster_so()
    lib = ctypes.CDLL(str(so_path))
    lib.rasterize_uv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.rasterize_uv.restype = None

    pos_c = np.ascontiguousarray(verts, dtype=np.float32)
    nrm_c = np.ascontiguousarray(normals, dtype=np.float32)
    uv_c = np.ascontiguousarray(uvs, dtype=np.float32)
    f_c = np.ascontiguousarray(faces, dtype=np.int32)

    out_pos = np.zeros((res, res, 3), dtype=np.float32)
    out_nrm = np.zeros((res, res, 3), dtype=np.float32)
    out_valid = np.zeros((res, res), dtype=np.uint8)

    lib.rasterize_uv(
        pos_c.ctypes.data,
        nrm_c.ctypes.data,
        uv_c.ctypes.data,
        f_c.ctypes.data,
        int(f_c.shape[0]),
        int(res),
        int(res),
        out_pos.ctypes.data,
        out_nrm.ctypes.data,
        out_valid.ctypes.data,
    )
    return out_pos, out_nrm, out_valid.astype(bool)


def _compute_multiscale_relief(
    verts_hi: np.ndarray,
    faces_hi: np.ndarray,
    pos_map: np.ndarray,
    valid_mask: np.ndarray,
    iters_list: tuple[int, int, int] = (3, 15, 45),
    lam: float = 0.5,
    mu: float = -0.53,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed Taubin displacement at 3 scales and project onto UV grid."""
    v0 = verts_hi.astype(np.float32)
    W = _build_uniform_adjacency(v0.shape[0], faces_hi)

    max_iters = max(iters_list)
    v_cur = v0.copy()
    relief_verts: dict[int, np.ndarray] = {}
    targets = set(iters_list)

    for step in range(1, max_iters + 1):
        avg = W.dot(v_cur)
        v_cur = v_cur + np.float32(lam) * (avg - v_cur)
        avg = W.dot(v_cur)
        v_cur = v_cur + np.float32(mu) * (avg - v_cur)
        if step in targets:
            n_smooth = _compute_smooth_normals(v_cur, faces_hi)
            relief_verts[step] = np.sum((v0 - v_cur) * n_smooth, axis=1).astype(np.float32)

    stacked = np.stack([relief_verts[k] for k in iters_list], axis=1)
    tree = cKDTree(v0)
    query_pts = pos_map[valid_mask]
    dists, idxs = tree.query(query_pts, k=3, workers=2)
    w = 1.0 / np.maximum(dists, 1e-6)
    w /= np.sum(w, axis=1, keepdims=True)
    interp = np.sum(stacked[idxs] * w[..., None], axis=1).astype(np.float32)

    out = []
    h, w_img = valid_mask.shape
    for c in range(3):
        buf = np.zeros((h, w_img), dtype=np.float32)
        buf[valid_mask] = interp[:, c]
        out.append(buf)
    return out[0], out[1], out[2]


def _render_bake_diag(
    out_path: Path,
    char_name: str,
    uvs: np.ndarray,
    faces_uv: np.ndarray,
    normal_high: np.ndarray,
    ao: np.ndarray,
    relief_fine: np.ndarray,
    relief_med: np.ndarray,
    valid_mask: np.ndarray,
) -> None:
    """Save a 2x2 diagnostic sheet (UV layout, normal_high, ao, relief)."""
    tile = 768
    canvas = Image.new("RGB", (tile * 2, tile * 2), (24, 27, 34))
    draw = ImageDraw.Draw(canvas)

    uv_img = np.full((tile, tile, 3), [24, 27, 34], dtype=np.uint8)
    vm_small = np.asarray(
        Image.fromarray((valid_mask * 255).astype(np.uint8), mode="L").resize((tile, tile), Image.NEAREST)
    )
    uv_img[vm_small > 127] = [52, 68, 92]
    t0 = Image.fromarray(uv_img, mode="RGB")
    d0 = ImageDraw.Draw(t0)
    step = max(1, faces_uv.shape[0] // 25000)
    pts_px = uvs * float(tile - 1)
    for f in faces_uv[::step]:
        p0 = (float(pts_px[f[0], 0]), float(pts_px[f[0], 1]))
        p1 = (float(pts_px[f[1], 0]), float(pts_px[f[1], 1]))
        p2 = (float(pts_px[f[2], 0]), float(pts_px[f[2], 1]))
        d0.line([p0, p1, p2, p0], fill=(155, 200, 255), width=1)
    canvas.paste(t0, (0, 0))

    t1 = Image.fromarray((np.clip(normal_high, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").resize(
        (tile, tile), Image.BILINEAR
    )
    canvas.paste(t1, (tile, 0))

    ao_u8 = (np.clip(ao, 0.0, 1.0) * 255.0).astype(np.uint8)
    t2 = Image.fromarray(np.stack([ao_u8, ao_u8, ao_u8], axis=-1), mode="RGB").resize(
        (tile, tile), Image.BILINEAR
    )
    canvas.paste(t2, (0, tile))

    rel = relief_fine + 0.65 * relief_med
    vals = rel[valid_mask]
    scale = float(np.percentile(np.abs(vals), 98.5)) if vals.size else 1e-3
    scale = max(scale, 1e-5)
    norm = np.clip(rel / scale, -1.0, 1.0)
    heat = np.zeros((*rel.shape, 3), dtype=np.float32)
    pos_m = np.maximum(norm, 0.0)
    neg_m = np.maximum(-norm, 0.0)
    heat[..., 0] = 0.5 + 0.5 * pos_m - 0.35 * neg_m
    heat[..., 1] = 0.5 - 0.32 * pos_m - 0.20 * neg_m
    heat[..., 2] = 0.5 - 0.40 * pos_m + 0.5 * neg_m
    heat[~valid_mask] = [0.09, 0.11, 0.13]
    t3 = Image.fromarray((np.clip(heat, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").resize(
        (tile, tile), Image.BILINEAR
    )
    canvas.paste(t3, (tile, tile))

    labels = [
        (12, 10, f"{char_name} - UV Layout ({faces_uv.shape[0]:,} tris, cov {100.0 * valid_mask.mean():.1f}%)"),
        (tile + 12, 10, "normal_high.png (OpenGL +Y tangent)"),
        (12, tile + 10, "ao.png (Cycles CPU adaptive)"),
        (tile + 12, tile + 10, f"relief_fine + 0.65*relief_med (+/-{scale*1000:.2f} mm)"),
    ]
    for x, y, text in labels:
        draw.rectangle([x - 4, y - 2, x + len(text) * 7 + 6, y + 18], fill=(16, 18, 24))
        draw.text((x, y), text, fill=(240, 244, 250))

    canvas.save(out_path)


def _check_alignment(
    valid_mask: np.ndarray,
    normal_high: np.ndarray,
    ao: np.ndarray,
    margin: int = 6,
) -> dict[str, float]:
    """Verify pixel-for-pixel UV alignment between pos_map/valid_mask and Blender bakes."""
    from scipy.ndimage import binary_dilation

    cov = valid_mask.astype(np.float32)
    ao_c = ao.astype(np.float32)
    nrm_dev = (
        np.abs(normal_high[..., 0] - 0.5)
        + np.abs(normal_high[..., 1] - 0.5)
        + np.abs(normal_high[..., 2] - 1.0)
    )
    is_bg_nrm = (nrm_dev < 0.01) | (normal_high.max(axis=-1) < 0.01)
    fg = (~is_bg_nrm) | (ao_c > 0.005)
    dev_same = float(np.mean(nrm_dev[valid_mask]))
    dev_flip = float(np.mean(nrm_dev[valid_mask[::-1, :]]))
    dil_same = binary_dilation(valid_mask, iterations=max(1, int(margin)))
    dil_flip = binary_dilation(valid_mask[::-1, :], iterations=max(1, int(margin)))
    iou_same = float((fg & dil_same).sum()) / max(float((fg | dil_same).sum()), 1.0)
    iou_flip = float((fg & dil_flip).sum()) / max(float((fg | dil_flip).sum()), 1.0)
    ao_vals = ao_c[valid_mask]
    ao_mean = float(ao_vals.mean()) if ao_vals.size else 0.0
    ao_p05 = float(np.percentile(ao_vals, 5)) if ao_vals.size else 0.0
    ao_p95 = float(np.percentile(ao_vals, 95)) if ao_vals.size else 0.0
    ao_outside = float(ao_c[~dil_same].mean()) if (~dil_same).any() else 0.0
    nrm_z = (normal_high[..., 2] * 2.0 - 1.0)[valid_mask]
    nrm_neg_pct = float(100.0 * (nrm_z < 0.0).mean()) if nrm_z.size else 0.0
    return {
        "uv_coverage_pct": float(100.0 * cov.mean()),
        "align_iou_same": round(iou_same, 4),
        "align_iou_flipY": round(iou_flip, 4),
        "nrm_dev_same": round(dev_same, 4),
        "nrm_dev_flipY": round(dev_flip, 4),
        "nrm_neg_z_pct": round(nrm_neg_pct, 4),
        "ao_mean": round(ao_mean, 4),
        "ao_p05": round(ao_p05, 4),
        "ao_p95": round(ao_p95, 4),
        "ao_outside_margin": round(ao_outside, 4),
        "nrm_z_mean": round(float(nrm_z.mean()), 4) if nrm_z.size else 0.0,
    }


def _heal_ao_speckles(
    ao: np.ndarray,
    valid_mask: np.ndarray,
    dead_thresh: float = 0.01,
    neighbor_thresh: float = 0.12,
    radius: int = 2,
) -> tuple[np.ndarray, int]:
    """Fill isolated zero/ray-miss AO dots inside valid UV islands without touching real crevices."""
    from scipy.ndimage import uniform_filter

    dead = valid_mask & (ao < float(dead_thresh))
    if not dead.any():
        return ao, 0

    alive = valid_mask & (~dead)
    k = 2 * int(radius) + 1
    alive_f = alive.astype(np.float32)
    num = uniform_filter(np.where(alive, ao, 0.0), size=k, mode="nearest")
    den = uniform_filter(alive_f, size=k, mode="nearest")
    local_mean = num / np.maximum(den, 1e-6)
    heal_mask = dead & (den > 0.15) & (local_mean > float(neighbor_thresh))
    count = int(heal_mask.sum())
    if count == 0:
        return ao, 0

    out = ao.copy()
    out[heal_mask] = np.clip(local_mean[heal_mask], 0.0, 1.0)
    return out.astype(np.float32), count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("char_name")
    parser.add_argument("input_glb", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--target-tris", type=int, default=85000)
    parser.add_argument("--res", type=int, default=2048)
    parser.add_argument("--ao-samples", type=int, default=28)
    parser.add_argument("--cage-extrusion", type=float, default=0.005)
    parser.add_argument("--max-ray-distance", type=float, default=0.012)
    parser.add_argument("--margin", type=int, default=6)
    parser.add_argument("--padding", type=int, default=8)
    parser.add_argument("--weld-dist", type=float, default=1e-6)
    parser.add_argument("--min-hi-comp-faces", type=int, default=1500)
    parser.add_argument("--min-lo-comp-faces", type=int, default=300)
    parser.add_argument("--taubin-iters", type=int, default=7)
    parser.add_argument("--taubin-lam", type=float, default=0.5)
    parser.add_argument("--taubin-mu", type=float, default=-0.52)
    parser.add_argument("--lo-polish-iters", type=int, default=2)
    parser.add_argument("--decimator", choices=("blender", "pyfqmr"), default="blender")
    args = parser.parse_args()

    t_start = time.monotonic()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    input_glb = args.input_glb.resolve()

    print(f"[{args.char_name}] Loading, welding, cleaning & Taubin-smoothing high-poly: {input_glb}")
    v_hi, f_hi, hi_info = _load_clean_and_smooth_highpoly(
        input_glb,
        weld_dist=args.weld_dist,
        min_hi_comp_faces=args.min_hi_comp_faces,
        taubin_iters=args.taubin_iters,
        taubin_lam=args.taubin_lam,
        taubin_mu=args.taubin_mu,
    )
    t_load = time.monotonic()
    bmin_hi, bmax_hi = v_hi.min(axis=0), v_hi.max(axis=0)
    print(
        f"[{args.char_name}] Cleaned/smoothed high-poly: {v_hi.shape[0]:,} verts, {f_hi.shape[0]:,} tris, "
        f"bounds min={bmin_hi.round(4).tolist()} max={bmax_hi.round(4).tolist()} ({t_load - t_start:.2f}s)"
    )

    # 1. Decimate + strict Blender bmesh watertight repair + 2 gentle Taubin polish iters.
    v_lo, f_lo, n_lo, v_hi = _decimate_and_repair_lowpoly(
        v_hi,
        f_hi,
        target_tris=args.target_tris,
        min_lo_comp_faces=args.min_lo_comp_faces,
        lo_polish_iters=args.lo_polish_iters,
        taubin_lam=args.taubin_lam,
        taubin_mu=args.taubin_mu,
        decimator=args.decimator,
        weld_dist=args.weld_dist,
    )
    t_dec = time.monotonic()
    bmin, bmax = v_lo.min(axis=0), v_lo.max(axis=0)
    print(
        f"[{args.char_name}] Decimated+repaired ({args.decimator}): {v_lo.shape[0]:,} verts, {f_lo.shape[0]:,} tris, "
        f"bounds min={bmin.round(5).tolist()} max={bmax.round(4).tolist()} ({t_dec - t_load:.2f}s)"
    )

    # Measure low->high surface distance to diagnose cage_extrusion/max_ray_distance.
    hi_tree = cKDTree(v_hi)
    lh_dists, _ = hi_tree.query(v_lo.astype(np.float64), k=1, workers=2)
    dist_stats = {
        "p95_mm": round(float(np.percentile(lh_dists, 95) * 1000.0), 3),
        "p99_mm": round(float(np.percentile(lh_dists, 99) * 1000.0), 3),
        "max_mm": round(float(lh_dists.max() * 1000.0), 3),
    }
    print(f"[{args.char_name}] lo->hi vertex distance: {json.dumps(dist_stats)}")

    # 2. HARD ASSERT watertightness via trimesh welded by position BEFORE xatlas unwrap.
    topo_pre = _assert_watertight_trimesh(
        f"{args.char_name}:pre_xatlas",
        v_lo,
        f_lo,
        min_comp_faces=args.min_lo_comp_faces,
        max_abs_min_y=1e-4,
    )

    # 3. xatlas UV unwrap (padding=8 for zero UV seam bleed).
    v_uv, n_uv, uvs, f_uv = _unwrap_xatlas(v_lo, f_lo, n_lo, args.res, padding=args.padding)
    t_uv = time.monotonic()
    print(
        f"[{args.char_name}] xatlas UV unwrap (pad={args.padding}): {v_uv.shape[0]:,} split verts, {f_uv.shape[0]:,} tris, "
        f"uv=[{uvs.min():.4f}, {uvs.max():.4f}] ({t_uv - t_dec:.2f}s)"
    )

    lowpoly_glb = out_dir / "lowpoly_uv.glb"
    _write_glb(lowpoly_glb, v_uv, n_uv, f_uv, uvs=uvs, mesh_name="CharacterMesh")

    # Re-verify written GLB via trimesh.load(process=True).
    topo_glb = _assert_watertight_trimesh(
        f"{args.char_name}:lowpoly_uv.glb",
        v_uv,
        f_uv,
        min_comp_faces=args.min_lo_comp_faces,
        max_abs_min_y=0.002,
        glb_path=lowpoly_glb,
    )

    # 4. Rasterize UV geometry maps.
    pos_map, normal_low, valid_mask = _rasterize_uv_maps(v_uv, n_uv, uvs, f_uv, args.res)
    np.save(out_dir / "pos_map.npy", pos_map)
    np.save(out_dir / "normal_low.npy", normal_low)
    np.save(out_dir / "valid_mask.npy", valid_mask)
    t_rast = time.monotonic()
    print(
        f"[{args.char_name}] Rasterized UV maps {args.res}x{args.res}: "
        f"coverage={100.0 * valid_mask.mean():.2f}% ({t_rast - t_uv:.2f}s)"
    )

    # 5. Multi-scale Taubin relief from cleaned/smoothed high-poly.
    relief_fine, relief_med, relief_coarse = _compute_multiscale_relief(
        v_hi, f_hi, pos_map, valid_mask, iters_list=(3, 15, 45)
    )
    np.save(out_dir / "relief_fine.npy", relief_fine)
    np.save(out_dir / "relief_med.npy", relief_med)
    np.save(out_dir / "relief_coarse.npy", relief_coarse)
    t_rel = time.monotonic()
    print(
        f"[{args.char_name}] Multi-scale relief projected (fine/med/coarse) "
        f"std=({relief_fine[valid_mask].std()*1000:.3f}, {relief_med[valid_mask].std()*1000:.3f}, "
        f"{relief_coarse[valid_mask].std()*1000:.3f}) mm ({t_rel - t_rast:.2f}s)"
    )

    # 6. Blender Cycles bake (normal_high.png + ao.png) from cleaned/smoothed high-poly GLB.
    bake_script = LIB_DIR / "_blender_bake.py"
    n_hi = _compute_smooth_normals(v_hi, f_hi)
    with tempfile.TemporaryDirectory(prefix="hi_clean_bake_") as td:
        hi_clean_glb = Path(td) / "high_clean.glb"
        _write_glb(hi_clean_glb, v_hi, n_hi, f_hi, uvs=None, mesh_name="HighPolyClean")
        run_blender(
            bake_script,
            [
                hi_clean_glb,
                lowpoly_glb,
                out_dir,
                args.res,
                args.ao_samples,
                args.cage_extrusion,
                args.max_ray_distance,
                args.margin,
            ],
            threads=2,
            check=True,
        )
    t_bake = time.monotonic()
    print(f"[{args.char_name}] Cycles bake complete ({t_bake - t_rel:.2f}s)")

    normal_high = (
        np.asarray(Image.open(out_dir / "normal_high.png").convert("RGB"), dtype=np.float32) / 255.0
    )
    ao = np.asarray(Image.open(out_dir / "ao.png").convert("L"), dtype=np.float32) / 255.0
    ao, ao_healed_px = _heal_ao_speckles(ao, valid_mask)
    if ao_healed_px > 0:
        ao_u8 = (np.clip(ao, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(np.stack([ao_u8, ao_u8, ao_u8], axis=-1), mode="RGB").save(out_dir / "ao.png")
        print(f"[{args.char_name}] Healed {ao_healed_px} isolated dead AO pixels")

    metrics = _check_alignment(valid_mask, normal_high, ao, margin=args.margin)
    metrics["ao_healed_pixels"] = int(ao_healed_px)
    diag_path = out_dir / "bake_diag.png"
    _render_bake_diag(
        diag_path,
        args.char_name,
        uvs,
        f_uv,
        normal_high,
        ao,
        relief_fine,
        relief_med,
        valid_mask,
    )

    meta = {
        "char_name": args.char_name,
        "input_glb": str(input_glb),
        "high_verts": int(v_hi.shape[0]),
        "high_tris": int(f_hi.shape[0]),
        "low_verts": int(v_uv.shape[0]),
        "low_welded_verts": int(topo_glb["verts"]),
        "low_tris": int(f_uv.shape[0]),
        "res": int(args.res),
        "padding": int(args.padding),
        "margin": int(args.margin),
        "cage_extrusion": float(args.cage_extrusion),
        "max_ray_distance": float(args.max_ray_distance),
        "decimator": args.decimator,
        "bounds_min": bmin.astype(float).tolist(),
        "bounds_max": bmax.astype(float).tolist(),
        "high_cleanup": hi_info,
        "topology_pre_xatlas": topo_pre,
        "topology": topo_glb,
        "lo_to_hi_dist_mm": dist_stats,
        "timings_s": {
            "load_clean_smooth": round(t_load - t_start, 2),
            "decimate_repair": round(t_dec - t_load, 2),
            "xatlas": round(t_uv - t_dec, 2),
            "rasterize": round(t_rast - t_uv, 2),
            "relief": round(t_rel - t_rast, 2),
            "cycles_bake": round(t_bake - t_rel, 2),
            "total": round(time.monotonic() - t_start, 2),
        },
        "metrics": metrics,
    }
    (out_dir / "bake_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{args.char_name}] Metrics: {json.dumps(metrics)}")
    print(f"[{args.char_name}] Topology: {json.dumps(topo_glb)}")
    print(f"[{args.char_name}] Saved diagnostic: {diag_path}")
    print(f"[{args.char_name}] DONE in {meta['timings_s']['total']:.2f}s")


if __name__ == "__main__":
    main()
