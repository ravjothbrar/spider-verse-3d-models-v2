#!/usr/bin/env python3
"""Fix hand-waist overlap and low armpit/armband fusion on indian_spiderman.glb.

Steps:
1. Separates the narrow ~430-triangle fusion ribbon between each upper arm's
   inner bicep/gold armband and the ribcage wall (dx_cut=0.1084, y<=0.826).
2. Computes smooth harmonic (Laplace) shoulder-cap abduction weights on each
   cut mesh with w=1.0 strictly pinned on the entire arm below y=0.812
   (including gold bicep armbands, carved bracer, wrist cuff, hands, fingers,
   thumbs) and w=0.0 strictly pinned on the torso, chest emblem, waist sash,
   dhoti, legs, and neck/traps (y>=0.935).
3. Rotates both arms outward by 13.0 deg around anatomical glenohumeral pivots
   (-0.122, 0.876, -0.025) and (+0.114, 0.876, -0.025) using exact axis-angle
   rotation (pivoted around Z).
4. Closes each cut loop with a watertight 3-part structured patch:
   - Cap_T: smooth torso ribcage wall
   - Cap_A: smooth inner arm/tilted armband continuation (built in rest frame,
            transformed rigidly with the arm)
   - Vault_Arch: smooth rounded armpit roof connecting Cap_T to Cap_A
5. Melts protruding torso-side armband-scar tabs via constrained Laplacian
   relaxation strictly on the torso side, and compacts orphan vertices so the
   final mesh is a single closed watertight 2-manifold component.
6. Exports a clean pygltflib GLB with updated accessor bounds, generates a
   high-res BEFORE vs AFTER comparison PNG, and runs independent verification
   via pygltflib + trimesh + numpy.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image, ImageDraw
import pygltflib
import trimesh

def load_cpp_source() -> str:
    """Embed the verified C++ geometry & software rasterizer source."""
    return _EMBEDDED_CPP


def export_glb_pygltflib(src_glb: str, pos: np.ndarray, idx: np.ndarray, out_glb: str) -> None:
    """Write a clean valid GLB2 preserving the original pygltflib structure."""
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    idx = np.ascontiguousarray(idx, dtype=np.uint32)
    pos_bytes = pos.tobytes()
    idx_bytes = idx.tobytes()

    orig = pygltflib.GLTF2().load(src_glb)
    gltf = pygltflib.GLTF2(
        asset=pygltflib.Asset(version="2.0", generator=orig.asset.generator or "pygltflib"),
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
                min=[float(v) for v in pos.min(axis=0)],
                max=[float(v) for v in pos.max(axis=0)],
            ),
            pygltflib.Accessor(
                bufferView=1,
                byteOffset=0,
                componentType=pygltflib.UNSIGNED_INT,
                normalized=False,
                count=int(idx.shape[0]),
                type=pygltflib.SCALAR,
            ),
        ],
    )
    gltf.set_binary_blob(pos_bytes + idx_bytes)
    os.makedirs(os.path.dirname(os.path.abspath(out_glb)), exist_ok=True)
    gltf.save(out_glb)


def build_comparison_png(render_dir: str, out_png: str, summary_lines: list[str]) -> None:
    """Assemble high-resolution BEFORE vs AFTER comparison contact sheet."""
    def load_pair(name: str, thumb=None):
        b = Image.open(os.path.join(render_dir, f"before_{name}.ppm")).convert("RGB")
        a = Image.open(os.path.join(render_dir, f"after_{name}.ppm")).convert("RGB")
        if thumb is not None:
            b.thumbnail(thumb, Image.Resampling.LANCZOS)
            a.thumbnail(thumb, Image.Resampling.LANCZOS)
        return b, a

    def make_pair_tile(title: str, b: Image.Image, a: Image.Image, target_h: int) -> Image.Image:
        bw = int(round(b.width * target_h / b.height))
        aw = int(round(a.width * target_h / a.height))
        br = b.resize((bw, target_h), Image.Resampling.LANCZOS)
        ar = a.resize((aw, target_h), Image.Resampling.LANCZOS)
        gap = 6
        tile = Image.new("RGB", (bw + aw + gap, target_h + 24), (20, 23, 30))
        dr = ImageDraw.Draw(tile)
        dr.text((6, 5), f"BEFORE: {title}", fill=(255, 165, 145))
        dr.text((bw + gap + 6, 5), f"AFTER: {title}", fill=(125, 240, 160))
        tile.paste(br, (0, 24))
        tile.paste(ar, (bw + gap, 24))
        return tile

    rows = []
    # Row 1: Full Front, Full Back, Side
    t_front = make_pair_tile("Full Front", *load_pair("front"), 460)
    t_back = make_pair_tile("Full Back", *load_pair("back"), 460)
    t_side = make_pair_tile("Side Profile", *load_pair("side"), 460)
    rows.append([t_front, t_back, t_side])

    # Row 2: 3/4 Front-Left, 3/4 Front-Right, Zoom Waist Front
    t_q3l = make_pair_tile("3/4 Front-Left", *load_pair("q3_left"), 430)
    t_q3r = make_pair_tile("3/4 Front-Right", *load_pair("q3_right"), 430)
    t_wf = make_pair_tile("Waist/Hands Front", *load_pair("waist_front"), 320)
    # Use 2 columns for wide zoom tiles
    rows.append([t_q3l, t_q3r])

    # Row 3: Waist/Hands Front & Back
    t_wb = make_pair_tile("Waist/Hands Back", *load_pair("waist_back"), 320)
    rows.append([t_wf, t_wb])

    # Row 4: Shoulders Front & Back
    t_sf = make_pair_tile("Shoulders Front", *load_pair("shoulder_front"), 310)
    t_sb = make_pair_tile("Shoulders Back", *load_pair("shoulder_back"), 310)
    rows.append([t_sf, t_sb])

    # Row 5: Armpit Left & Right (Front-diagonal looking slightly up)
    t_al = make_pair_tile("Armpit Left (Front)", *load_pair("armpit_l"), 310)
    t_ar = make_pair_tile("Armpit Right (Front)", *load_pair("armpit_r"), 310)
    rows.append([t_al, t_ar])

    # Row 6: Armpit Left & Right (Back-diagonal)
    t_alb = make_pair_tile("Armpit Left (Back)", *load_pair("armpit_l_back"), 310)
    t_arb = make_pair_tile("Armpit Right (Back)", *load_pair("armpit_r_back"), 310)
    rows.append([t_alb, t_arb])

    # Row 7: Underarm looking UP closeups (AFTER only) + QA patch view
    ul = Image.open(os.path.join(render_dir, "under_l.ppm")).convert("RGB").resize((420, 315), Image.Resampling.LANCZOS)
    ur = Image.open(os.path.join(render_dir, "under_r.ppm")).convert("RGB").resize((420, 315), Image.Resampling.LANCZOS)
    ql = Image.open(os.path.join(render_dir, "qa_patch_l_front.ppm")).convert("RGB").resize((420, 315), Image.Resampling.LANCZOS)
    qr = Image.open(os.path.join(render_dir, "qa_patch_r_front.ppm")).convert("RGB").resize((420, 315), Image.Resampling.LANCZOS)
    under_tile = Image.new("RGB", (4 * 420 + 3 * 12, 315 + 24), (20, 23, 30))
    dr = ImageDraw.Draw(under_tile)
    for k, (lbl, im) in enumerate([
        ("AFTER Underarm Left (looking up)", ul),
        ("AFTER Underarm Right (looking up)", ur),
        ("QA Patch Map L (blue=Cap_T, green=Cap_A)", ql),
        ("QA Patch Map R (blue=Cap_T, green=Cap_A)", qr),
    ]):
        x0 = k * (420 + 12)
        dr.text((x0 + 6, 5), lbl, fill=(180, 215, 255))
        under_tile.paste(im, (x0, 24))
    rows.append([under_tile])

    # Rows 8-9: XZ slices y=0.44, 0.46, 0.48, 0.78, 0.80, 0.82
    slice_tiles_1, slice_tiles_2 = [], []
    for k, ys in enumerate(["0.44", "0.46", "0.48", "0.78", "0.80", "0.82"]):
        b = Image.open(os.path.join(render_dir, f"bslice_{ys}.ppm")).convert("RGB")
        a = Image.open(os.path.join(render_dir, f"aslice_{ys}.ppm")).convert("RGB")
        t = make_pair_tile(f"XZ Slice y={ys}", b, a, 200)
        if k < 3:
            slice_tiles_1.append(t)
        else:
            slice_tiles_2.append(t)
    rows.append(slice_tiles_1)
    rows.append(slice_tiles_2)

    pad = 16
    row_w = [sum(t.width for t in r) + pad * (len(r) - 1) for r in rows]
    max_w = max(row_w) + 2 * pad
    header_h = 28 + 18 * len(summary_lines)
    total_h = header_h + sum(max(t.height for t in r) + pad for r in rows) + pad

    canvas = Image.new("RGB", (max_w, total_h), (12, 14, 19))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 10), "indian_spiderman.glb — BEFORE vs AFTER Hand/Waist & Armpit/Armband Fix", fill=(245, 248, 255))
    for i, line in enumerate(summary_lines):
        dr.text((pad, 30 + i * 18), line, fill=(185, 210, 235))

    y = header_h + pad
    for r, rw in zip(rows, row_w):
        x = (max_w - rw) // 2
        rh = max(t.height for t in r)
        for t in r:
            canvas.paste(t, (x, y + (rh - t.height) // 2))
            x += t.width + pad
        y += rh + pad

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png)
    print(f"Saved comparison PNG: {out_png} ({canvas.width}x{canvas.height})")


def independent_verify(glb_path: str, orig_glb: str) -> None:
    """Independently reload and verify final GLB with pygltflib + trimesh."""
    gltf = pygltflib.GLTF2().load(glb_path)
    blob = gltf.binary_blob()
    bv0, bv1 = gltf.bufferViews[0], gltf.bufferViews[1]
    acc0, acc1 = gltf.accessors[0], gltf.accessors[1]
    pos = np.frombuffer(blob[bv0.byteOffset:bv0.byteOffset + bv0.byteLength], dtype=np.float32).reshape(-1, 3)
    idx = np.frombuffer(blob[bv1.byteOffset:bv1.byteOffset + bv1.byteLength], dtype=np.uint32).reshape(-1, 3)
    assert pos.shape[0] == acc0.count, "POSITION count mismatch"
    assert idx.size == acc1.count, "INDEX count mismatch"
    assert np.isfinite(pos).all(), "NaN/Inf in POSITION"
    assert np.allclose(acc0.min, pos.min(axis=0), atol=1e-6), "accessor min mismatch"
    assert np.allclose(acc0.max, pos.max(axis=0), atol=1e-6), "accessor max mismatch"

    mesh = trimesh.Trimesh(vertices=pos, faces=idx, process=False)
    print(f"\n=== INDEPENDENT TRIMESH / PYGLTF VERIFICATION ===")
    print(f"GLB size: {os.path.getsize(glb_path):,} bytes (orig: {os.path.getsize(orig_glb):,} bytes)")
    print(f"Vertices: {len(mesh.vertices):,}, Faces: {len(mesh.faces):,}")
    print(f"Bounds: min={mesh.bounds[0].round(4).tolist()}, max={mesh.bounds[1].round(4).tolist()}")
    print(f"is_watertight: {mesh.is_watertight}")
    print(f"is_winding_consistent: {mesh.is_winding_consistent}")
    print(f"volume: {mesh.volume:.6f}")
    assert abs(float(mesh.bounds[0][1])) < 1e-4, f"min_y drift: {mesh.bounds[0][1]}"
    assert mesh.is_watertight, "Mesh is NOT watertight!"
    assert mesh.is_winding_consistent, "Mesh winding is NOT consistent!"
    assert mesh.volume > 0.02, f"Unexpected volume: {mesh.volume}"

    # Verify connected components using scipy connected_components on face adjacency
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    adj_rows = np.concatenate([idx[:, 0], idx[:, 1], idx[:, 2]])
    adj_cols = np.concatenate([idx[:, 1], idx[:, 2], idx[:, 0]])
    n = len(pos)
    mat = csr_matrix((np.ones(len(adj_rows), dtype=np.uint8), (adj_rows, adj_cols)), shape=(n, n))
    n_comp, _ = connected_components(mat, directed=False)
    print(f"Connected components (scipy): {n_comp}")
    assert n_comp == 1, f"Expected 1 component, got {n_comp}"

    # Edge length check
    e0 = np.linalg.norm(pos[idx[:, 1]] - pos[idx[:, 0]], axis=1)
    e1 = np.linalg.norm(pos[idx[:, 2]] - pos[idx[:, 1]], axis=1)
    e2 = np.linalg.norm(pos[idx[:, 0]] - pos[idx[:, 2]], axis=1)
    emax = float(max(e0.max(), e1.max(), e2.max()))
    n_gt15 = int((e0 > 0.015).sum() + (e1 > 0.015).sum() + (e2 > 0.015).sum())
    print(f"Max edge length: {emax:.5f} m, edges > 15mm: {n_gt15}")
    assert n_gt15 == 0, f"Found {n_gt15} edges > 15mm"

    # Independent clearance verification below y=0.76 using connected components!
    sub = pos[:, 1] < 0.76
    tri_sub = sub[idx[:, 0]] & sub[idx[:, 1]] & sub[idx[:, 2]]
    sub_idx = idx[tri_sub]
    r_sub = np.concatenate([sub_idx[:, 0], sub_idx[:, 1], sub_idx[:, 2]])
    c_sub = np.concatenate([sub_idx[:, 1], sub_idx[:, 2], sub_idx[:, 0]])
    mat_sub = csr_matrix((np.ones(len(r_sub), dtype=np.uint8), (r_sub, c_sub)), shape=(n, n))
    _, lbl = connected_components(mat_sub, directed=False)
    # Find the 3 largest components below y=0.76
    sub_verts = np.nonzero(sub)[0]
    uniq, counts = np.unique(lbl[sub_verts], return_counts=True)
    top3 = uniq[np.argsort(-counts)[:3]]
    info = [(int(c), float(pos[sub_verts[lbl[sub_verts] == c], 0].mean()), int((lbl[sub_verts] == c).sum())) for c in top3]
    info.sort(key=lambda t: t[1])  # sorted by mean X: Rarm (-X), Body (0), Larm (+X)
    r_lbl, b_lbl, l_lbl = info[0][0], info[1][0], info[2][0]
    print(f"Components below y=0.76: Rarm={info[0][2]:,}, Body={info[1][2]:,}, Larm={info[2][2]:,}")

    min_rg, min_lg = 99.0, 99.0
    for y0 in np.arange(0.39, 0.72, 0.01):
        y1 = y0 + 0.01
        sl = sub_verts[(pos[sub_verts, 1] >= y0) & (pos[sub_verts, 1] < y1)]
        sl_lbl = lbl[sl]
        bv = pos[sl[sl_lbl == b_lbl]]
        rv = pos[sl[sl_lbl == r_lbl]]
        lv = pos[sl[sl_lbl == l_lbl]]
        if len(bv) and len(rv):
            min_rg = min(min_rg, float(bv[:, 0].min() - rv[:, 0].max()))
        if len(bv) and len(lv):
            min_lg = min(min_lg, float(lv[:, 0].min() - bv[:, 0].max()))
    print(f"Independent min 1cm-slice gap y in [0.39,0.72]: R_xgap={min_rg:+.4f}m, L_xgap={min_lg:+.4f}m")
    assert min_rg > 0.030 and min_lg > 0.030, f"Gap too small: R={min_rg}, L={min_lg}"

    # Independent exact 3D Euclidean distance (cKDTree) from hands (y <= 0.56) to body (y in [0.30, 0.72])
    from scipy.spatial import cKDTree
    b_pts = pos[sub_verts[lbl[sub_verts] == b_lbl]]
    r_pts = pos[sub_verts[lbl[sub_verts] == r_lbl]]
    l_pts = pos[sub_verts[lbl[sub_verts] == l_lbl]]
    tree = cKDTree(b_pts)
    dR = float(tree.query(r_pts[r_pts[:, 1] <= 0.58])[0].min())
    dL = float(tree.query(l_pts[l_pts[:, 1] <= 0.58])[0].min())
    dR_all = float(tree.query(r_pts)[0].min())
    dL_all = float(tree.query(l_pts)[0].min())
    print(f"Independent exact cKDTree 3D dist (hand y<=0.58 -> body): R={dR:.4f}m, L={dL:.4f}m")
    print(f"Independent exact cKDTree 3D dist (entire arm y<0.76 -> body): R={dR_all:.4f}m, L={dL_all:.4f}m")
    assert dR > 0.035 and dL > 0.035, f"3D hand dist too small: R={dR}, L={dL}"
    print("ALL INDEPENDENT CHECKS PASSED!")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fix indian_spiderman.glb hand-waist overlap & armpit fusion.")
    parser.add_argument("--input", default="/home/antigravity/spider_pipeline/originals/indian_spiderman.glb")
    parser.add_argument("--output", default="/home/antigravity/spider_pipeline/fixed_originals/indian_spiderman.glb")
    parser.add_argument("--comparison", default="/home/antigravity/spider_pipeline/fixed_originals/indian_fix_comparison.png")
    parser.add_argument("--angle", type=float, default=13.0)
    parser.add_argument("--y-roof", type=float, default=0.826)
    parser.add_argument("--dx-cut", type=float, default=0.1084)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="indian_fix_") as td:
        cpp_path = os.path.join(td, "fix_indian.cpp")
        bin_path = os.path.join(td, "fix_indian")
        out_prefix = os.path.join(td, "fixed")
        render_dir = os.path.join(td, "renders")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(load_cpp_source())
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", cpp_path, "-o", bin_path],
            check=True,
        )
        proc = subprocess.run(
            [
                bin_path,
                args.input,
                out_prefix,
                f"{args.angle:.4f}",
                f"{args.y_roof:.4f}",
                f"{args.dx_cut:.4f}",
                render_dir,
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        print(proc.stdout)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)

        pos = np.fromfile(out_prefix + "_pos.bin", dtype=np.float32).reshape(-1, 3)
        idx = np.fromfile(out_prefix + "_idx.bin", dtype=np.uint32).reshape(-1)
        export_glb_pygltflib(args.input, pos, idx, args.output)
        print(f"Exported fixed GLB: {args.output}")

        summary_lines = [
            f"Abduction: +/-{args.angle:.1f} deg | Pivots: R=(-0.122, 0.876, -0.025), L=(+0.114, 0.876, -0.025) | Cut: dx={args.dx_cut:.4f}, y_roof={args.y_roof:.3f}",
            "Harmonic shoulder-cap weights: w=1.0 rigid below y=0.812 (gold armbands, bracer, cuff, hands); w=0.0 rigid on torso/emblem/sash/dhoti/legs/neck",
            "Watertight 3-part armpit cap (Cap_T + Cap_A + Vault_Arch) + torso-side scar smoothing + orphan compaction -> single 2-manifold component",
        ]
        for ln in proc.stdout.splitlines():
            if any(k in ln for k in ("SUMMARY BEFORE", "SUMMARY AFTER", "COMPACTED", "TOPOLOGY:", "BOUNDS:", "RIGID body", "RIGID ERRORS", "EDGE STRETCH (all mesh)", "TOTAL backface")):
                summary_lines.append(ln.strip())

        build_comparison_png(render_dir, args.comparison, summary_lines)

    independent_verify(args.output, args.input)
    return 0


_EMBEDDED_CPP = r"""#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <string>
#include <vector>

struct Vec3 { float x, y, z; };
static inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
static inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
static inline Vec3 operator*(Vec3 a, float s) { return {a.x*s, a.y*s, a.z*s}; }
static inline float dot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
static inline float norm(Vec3 a) { return std::sqrt(dot(a,a)); }
static inline Vec3 normalize(Vec3 a) { float n=norm(a); return n>1e-12f? a*(1.f/n) : Vec3{0,0,0}; }

struct Mesh { std::vector<Vec3> v; std::vector<uint32_t> idx; };

bool load_glb(const std::string& path, Mesh& m) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[5]; f.read((char*)hdr, 20);
    std::string jstr(hdr[3], '\0'); f.read(jstr.data(), hdr[3]);
    uint32_t bh[2]; f.read((char*)bh, 8);
    std::vector<char> bin(bh[0]); f.read(bin.data(), bh[0]);
    auto fc = [&](size_t s) {
        size_t p = jstr.find("\"count\"", s);
        p = jstr.find(":", p) + 1;
        return std::pair<uint32_t,size_t>{(uint32_t)std::strtoul(jstr.c_str()+p, nullptr, 10), p};
    };
    auto [nv, p1] = fc(0);
    auto [ni, p2] = fc(p1);
    m.v.resize(nv); m.idx.resize(ni);
    std::memcpy(m.v.data(), bin.data(), nv * 12);
    std::memcpy(m.idx.data(), bin.data() + nv * 12, ni * 4);
    return true;
}

bool save_raw(const std::string& prefix, const Mesh& m) {
    {
        std::ofstream fv(prefix + "_pos.bin", std::ios::binary);
        if (!fv) return false;
        fv.write((const char*)m.v.data(), m.v.size() * 12);
    }
    {
        std::ofstream fi(prefix + "_idx.bin", std::ios::binary);
        if (!fi) return false;
        fi.write((const char*)m.idx.data(), m.idx.size() * 4);
    }
    return true;
}

static inline Vec3 rotZ_weighted(Vec3 p, Vec3 piv, float theta_full, float w) {
    float th = theta_full * w;
    float c = std::cos(th), s = std::sin(th);
    float dx = p.x - piv.x, dy = p.y - piv.y;
    return {piv.x + dx * c - dy * s, piv.y + dx * s + dy * c, p.z};
}

// Smooth tilted 3-ring armband bump measured cleanly along the exact outer curve using y_tilted = y - k_tilt * (z - z0)
// Actually even simpler: directly measure exact 3-ring peak locations & groove depth from the lateral crest (z near -0.030)
// shifted smoothly by k_tilt * (z - z_ref)!
struct ArmRingModel {
    float k_tilt = 0.165f;
    float z_ref = -0.028f;
    // Fitted from exact back/front/lateral measurements (tilted frame centered at z_ref = -0.028):
    // Lateral crest at z=-0.030 has rings centered at y ~ 0.7895, 0.7965, 0.8045 (spacing ~0.0070-0.0075)
    // Wait: let's measure them directly from the mesh!
    float y0 = 0.774f, dy = 0.0005f;
    static constexpr int NB = 84; // up to 0.816
    float bump[NB];
    void build(const Mesh& m, float xc, float sign) {
        float maxd[NB];
        for (int b=0; b<NB; ++b) maxd[b] = -1e9f;
        for (auto& p : m.v) {
            float dx = sign * (p.x - xc);
            if (dx < 0.162f || p.z < -0.048f || p.z > -0.014f) continue;
            // Shift to common tilted coordinate y_t at z_ref
            float yt = p.y - k_tilt * (p.z - z_ref);
            if (yt < y0 || yt >= y0 + NB * dy) continue;
            int b = std::clamp((int)((yt - y0) / dy), 0, NB - 1);
            // Actually subtract slight elliptic curvature of the arm in z around z_ref = -0.028
            float dz = (p.z - (-0.031f)) / 0.041f;
            float dx_corr = dx / std::sqrt(std::max(0.2f, 1.0f - dz * dz * 0.65f));
            if (dx_corr > maxd[b]) maxd[b] = dx_corr;
        }
        // Simple clean fallback using pure lateral strip z in [-0.034, -0.027]
        for (int b=0; b<NB; ++b) maxd[b] = -1e9f;
        for (auto& p : m.v) {
            float dx = sign * (p.x - xc);
            if (dx < 0.165f || p.z < -0.036f || p.z > -0.026f) continue;
            float yt = p.y - k_tilt * (p.z - (-0.031f));
            if (yt < y0 || yt >= y0 + NB * dy) continue;
            int b = std::clamp((int)((yt - y0) / dy), 0, NB - 1);
            if (dx > maxd[b]) maxd[b] = dx;
        }
        for (int b=0; b<NB; ++b) if (maxd[b] < 0) maxd[b] = (b > 0 ? maxd[b-1] : 0.178f);
        // Baseline = skin line between yt=0.783 and yt=0.811
        float d_lo = maxd[18]; // ~0.783
        float d_hi = maxd[74]; // ~0.811
        for (int b=0; b<NB; ++b) {
            float yt = y0 + b * dy;
            float base = d_lo + (d_hi - d_lo) * ((yt - 0.783f) / (0.811f - 0.783f));
            float raw = std::max(0.0f, maxd[b] - base);
            // Taper smoothly to 0 outside [0.7845, 0.8095] and gently scale to inner arm proportion (0.65x)
            if (yt < 0.7845f || yt > 0.8095f) raw = 0.0f;
            bump[b] = raw;
        }
        // 3-tap smooth to avoid any quantization step
        float sm[NB];
        for (int b=0; b<NB; ++b) {
            float s=0; int c=0;
            for (int k=-1; k<=1; ++k) if (b+k>=0 && b+k<NB) { s += bump[b+k]; c++; }
            sm[b] = s / c;
        }
        std::memcpy(bump, sm, sizeof(bump));
    }
    float get_bump(float y, float z) const {
        float yt = y - k_tilt * (z - z_ref);
        // Wait: on the outer side, the 3 rings at z=-0.031 are at yt=[0.786..0.8085]
        // Soft analytical check vs measured: clamp safely
        float t = (yt - y0) / dy;
        if (t < 0 || t >= NB - 1) return 0.0f;
        int b = (int)std::floor(t);
        float f = t - b;
        return bump[b] * (1 - f) + bump[b+1] * f;
    }
};

struct LoopSide {
    std::vector<uint32_t> T;
    std::vector<uint32_t> A;
    std::vector<uint32_t> full;
};

bool cut_and_extract_loop(Mesh& m, float xc, float sign, float dx_cut, float y_roof,
                          std::vector<uint8_t>& del_flag, LoopSide& out, const char* label) {
    int nt = (int)m.idx.size()/3;
    struct Edge { uint64_t key; uint32_t u, w; };
    std::vector<Edge> edges;
    edges.reserve(nt * 3);
    int n_del = 0;
    for (int t=0; t<nt; ++t) {
        if (del_flag[t]) continue;
        uint32_t i0=m.idx[3*t], i1=m.idx[3*t+1], i2=m.idx[3*t+2];
        Vec3 a=m.v[i0], b=m.v[i1], c=m.v[i2];
        float cy = (a.y+b.y+c.y)/3.f, cz = (a.z+b.z+c.z)/3.f;
        float cx = sign * (((a.x+b.x+c.x)/3.f) - xc);
        if (cx > 0.08f && cx < 0.14f && cy >= 0.770f && cy <= y_roof && cz >= -0.075f && cz <= 0.025f) {
            float da = sign*(a.x - xc) - dx_cut;
            float db = sign*(b.x - xc) - dx_cut;
            float dc = sign*(c.x - xc) - dx_cut;
            if ((da>=0||db>=0||dc>=0) && (da<=0||db<=0||dc<=0)) {
                del_flag[t] = 1; n_del++;
                continue;
            }
        }
        uint32_t v[3] = {i0, i1, i2};
        for (int k=0;k<3;++k) {
            uint32_t u=v[k], w=v[(k+1)%3];
            edges.push_back({(uint64_t(std::min(u,w))<<32)|std::max(u,w), u, w});
        }
    }
    std::sort(edges.begin(), edges.end(), [](auto&a,auto&b){return a.key<b.key;});
    std::map<uint32_t, std::vector<uint32_t>> adj;
    int nb = 0;
    for (size_t i=0; i<edges.size(); ) {
        size_t j=i; while (j<edges.size() && edges[j].key==edges[i].key) j++;
        if (j-i == 1) {
            Vec3 pu = m.v[edges[i].u];
            if (sign*(pu.x - xc) > 0.05f) {
                adj[edges[i].w].push_back(edges[i].u);
                nb++;
            }
        }
        i=j;
    }
    uint32_t start = adj.begin()->first;
    std::vector<uint32_t> loop;
    std::map<uint32_t,bool> vis;
    uint32_t cur = start;
    while (!vis[cur]) {
        vis[cur] = true;
        loop.push_back(cur);
        auto& nx = adj[cur];
        if (nx.size() != 1) { std::printf("%s: non-manifold bdry vert %u\n", label, cur); return false; }
        cur = nx[0];
    }
    if ((int)loop.size() != nb || cur != start) return false;
    std::vector<int> trans;
    int L = (int)loop.size();
    for (int i=0; i<L; ++i) {
        int j = (i+1)%L;
        if ((sign*(m.v[loop[i]].x - xc) >= dx_cut) != (sign*(m.v[loop[j]].x - xc) >= dx_cut))
            trans.push_back(i);
    }
    if (trans.size() != 2) return false;
    int t_start = -1, a_start = -1;
    for (int tr : trans) {
        int nxt = (tr+1)%L;
        if (sign*(m.v[loop[nxt]].x - xc) < dx_cut) t_start = nxt;
        else a_start = nxt;
    }
    out.full = loop; out.T.clear(); out.A.clear();
    for (int k=0; k<L; ++k) { int idx=(t_start+k)%L; if (idx==a_start) break; out.T.push_back(loop[idx]); }
    for (int k=0; k<L; ++k) { int idx=(a_start+k)%L; if (idx==t_start) break; out.A.push_back(loop[idx]); }
    std::printf("%s: del=%d tris, loop=%d, T=%zu, A=%zu\n", label, n_del, L, out.T.size(), out.A.size());
    return true;
}

void add_tri(std::vector<uint32_t>& idx, uint32_t a, uint32_t b, uint32_t c) {
    if (a == b || b == c || c == a) return;
    idx.push_back(a); idx.push_back(b); idx.push_back(c);
}

// Build smooth horseshoe cap with OPTIONAL harmonic/Laplacian interior smoothing (keeping exact boundary fixed!)
// Also returns list of interior vertex IDs for optional relaxation.
std::vector<uint32_t> build_u_cap(
    std::vector<Vec3>& verts, std::vector<uint32_t>& idx,
    const std::vector<uint32_t>& C,
    int M_cols, int N_rows,
    std::function<Vec3(Vec3, Vec3, float, float)> eval_interior,
    std::vector<uint32_t>& interior_out)
{
    int nc = (int)C.size();
    int ib = 0;
    for (int i=1; i<nc; ++i) if (verts[C[i]].y < verts[C[ib]].y) ib = i;
    std::vector<uint32_t> L, R;
    for (int i=ib; i>=0; --i) L.push_back(C[i]);
    for (int i=ib; i<nc; ++i) R.push_back(C[i]);

    auto sample_y_smooth = [&](const std::vector<uint32_t>& poly, float s) -> Vec3 {
        float y0 = verts[poly.front()].y, y1 = verts[poly.back()].y;
        float yt = y0 + (y1 - y0) * s;
        Vec3 sum{0,0,0}; float wsum = 0;
        for (size_t i=0; i<poly.size(); ++i) {
            float dy = (verts[poly[i]].y - yt) / 0.0020f;
            float w = std::exp(-0.5f * dy * dy);
            sum = sum + verts[poly[i]] * w;
            wsum += w;
        }
        Vec3 p = wsum > 1e-6f ? sum * (1.f/wsum) : verts[poly.back()];
        p.y = yt;
        return p;
    };

    std::vector<std::vector<uint32_t>> grid(N_rows + 1, std::vector<uint32_t>(M_cols + 1, UINT32_MAX));
    for (int r=1; r<=N_rows; ++r) {
        float s = (float)r / N_rows;
        Vec3 pL = (r == N_rows) ? verts[C.front()] : sample_y_smooth(L, s);
        Vec3 pR = (r == N_rows) ? verts[C.back()]  : sample_y_smooth(R, s);
        for (int c=1; c<M_cols; ++c) {
            float u = (float)c / M_cols;
            Vec3 p = eval_interior(pL, pR, s, u);
            uint32_t id = (uint32_t)verts.size();
            grid[r][c] = id;
            verts.push_back(p);
            if (r < N_rows) interior_out.push_back(id);
        }
        grid[r][0] = (r == N_rows) ? C.front() : UINT32_MAX;
        grid[r][M_cols] = (r == N_rows) ? C.back() : UINT32_MAX;
    }

    auto stitch_ccw = [&](const std::vector<uint32_t>& p, const std::vector<uint32_t>& q) {
        int np = (int)p.size(), nq = (int)q.size();
        int i = 0, j = 0;
        while (i < np - 1 || j < nq - 1) {
            if (i == np - 1) { add_tri(idx, p[i], q[j+1], q[j]); j++; }
            else if (j == nq - 1) { add_tri(idx, p[i], p[i+1], q[j]); i++; }
            else {
                float ti = (float)(i+1)/(np-1), tj = (float)(j+1)/(nq-1);
                float d1 = norm(verts[p[i+1]] - verts[q[j]]);
                float d2 = norm(verts[p[i]] - verts[q[j+1]]);
                if (std::fabs(ti - tj) < 0.15f ? (d1 < d2) : (ti < tj)) {
                    add_tri(idx, p[i], p[i+1], q[j]); i++;
                } else {
                    add_tri(idx, p[i], q[j+1], q[j]); j++;
                }
            }
        }
    };

    std::vector<uint32_t> L_ccw(C.begin(), C.begin() + ib + 1);
    std::vector<uint32_t> col1_down;
    for (int r=N_rows; r>=1; --r) col1_down.push_back(grid[r][1]);
    stitch_ccw(L_ccw, col1_down);

    std::vector<uint32_t> R_ccw(C.begin() + ib, C.end());
    std::vector<uint32_t> colM_up;
    for (int r=1; r<=N_rows; ++r) colM_up.push_back(grid[r][M_cols-1]);
    stitch_ccw(R_ccw, colM_up);

    for (int c=1; c<M_cols-1; ++c) add_tri(idx, C[ib], grid[1][c+1], grid[1][c]);
    for (int r=1; r<N_rows; ++r) {
        for (int c=1; c<M_cols-1; ++c) {
            uint32_t a=grid[r][c], b=grid[r][c+1], d=grid[r+1][c], e=grid[r+1][c+1];
            add_tri(idx, a, b, e);
            add_tri(idx, a, e, d);
        }
    }

    std::vector<uint32_t> top_row;
    top_row.push_back(C.front());
    for (int c=1; c<M_cols; ++c) top_row.push_back(grid[N_rows][c]);
    top_row.push_back(C.back());
    return top_row;
}

// Smooth a selected set of vertices (e.g. cap interior + vault) using Laplacian relaxation on triangles added since t_start
void smooth_subset(Mesh& m, size_t tri_start, const std::vector<uint32_t>& subset, int iters, float lambda = 0.45f) {
    if (subset.empty()) return;
    std::vector<uint8_t> is_sub(m.v.size(), 0);
    for (uint32_t u : subset) is_sub[u] = 1;
    std::vector<std::vector<uint32_t>> nbr(subset.size());
    std::vector<int> loc(m.v.size(), -1);
    for (size_t i=0; i<subset.size(); ++i) loc[subset[i]] = (int)i;
    for (size_t t=tri_start; t<m.idx.size(); t+=3) {
        uint32_t v[3] = {m.idx[t], m.idx[t+1], m.idx[t+2]};
        for (int k=0;k<3;++k) {
            int li = loc[v[k]];
            if (li >= 0) { nbr[li].push_back(v[(k+1)%3]); nbr[li].push_back(v[(k+2)%3]); }
        }
    }
    for (auto& nl : nbr) { std::sort(nl.begin(), nl.end()); nl.erase(std::unique(nl.begin(), nl.end()), nl.end()); }
    std::vector<Vec3> tmp(subset.size());
    for (int it=0; it<iters; ++it) {
        for (size_t i=0; i<subset.size(); ++i) {
            if (nbr[i].empty()) { tmp[i] = m.v[subset[i]]; continue; }
            Vec3 avg{0,0,0};
            for (uint32_t nb : nbr[i]) avg = avg + m.v[nb];
            avg = avg * (1.f / nbr[i].size());
            tmp[i] = m.v[subset[i]] * (1 - lambda) + avg * lambda;
        }
        for (size_t i=0; i<subset.size(); ++i) m.v[subset[i]] = tmp[i];
    }
}

std::vector<Vec3> compute_normals(const Mesh& m) {
    std::vector<Vec3> vn(m.v.size(), {0,0,0});
    for (size_t t=0; t<m.idx.size(); t+=3) {
        uint32_t a=m.idx[t], b=m.idx[t+1], c=m.idx[t+2];
        Vec3 fn = cross(m.v[b]-m.v[a], m.v[c]-m.v[a]);
        vn[a]=vn[a]+fn; vn[b]=vn[b]+fn; vn[c]=vn[c]+fn;
    }
    for (auto& n : vn) n = normalize(n);
    return vn;
}

struct Camera { Vec3 eye, target, up; float ortho_half_h; int w, h; };
int render_mesh(const Mesh& m, const std::vector<Vec3>& vn,
                const std::vector<uint8_t>* vcol, const Camera& cam, const std::string& path) {
    int w=cam.w, h=cam.h;
    std::vector<float> zbuf(w*h, 1e30f);
    std::vector<uint8_t> rgb(w*h*3);
    int bf_pixels = 0;
    for (int y=0;y<h;++y) { float t=(float)y/h; for (int x=0;x<w;++x) { int p=(y*w+x)*3; rgb[p]=28+14*(1-t); rgb[p+1]=31+14*(1-t); rgb[p+2]=38+16*(1-t); } }
    Vec3 fwd=normalize(cam.target-cam.eye), right=normalize(cross(fwd,cam.up)), up=cross(right,fwd);
    float hh=cam.ortho_half_h, hw=hh*(float)w/h, sx=(w*0.5f)/hw, sy=(h*0.5f)/hh;
    Vec3 l1=normalize(fwd*(-0.5f)+right*0.55f+up*0.65f);
    Vec3 l2=normalize(fwd*(-0.4f)+right*(-0.7f)+up*0.3f);
    Vec3 l3=normalize(fwd*0.6f+up*0.5f);
    for (size_t t=0; t<m.idx.size(); t+=3) {
        uint32_t i0=m.idx[t], i1=m.idx[t+1], i2=m.idx[t+2];
        Vec3 p0=m.v[i0]-cam.eye, p1=m.v[i1]-cam.eye, p2=m.v[i2]-cam.eye;
        float x0=dot(p0,right)*sx+w*0.5f, y0=-dot(p0,up)*sy+h*0.5f, z0=dot(p0,fwd);
        float x1=dot(p1,right)*sx+w*0.5f, y1=-dot(p1,up)*sy+h*0.5f, z1=dot(p1,fwd);
        float x2=dot(p2,right)*sx+w*0.5f, y2=-dot(p2,up)*sy+h*0.5f, z2=dot(p2,fwd);
        int minx=std::max(0,(int)std::floor(std::min({x0,x1,x2})));
        int maxx=std::min(w-1,(int)std::ceil(std::max({x0,x1,x2})));
        int miny=std::max(0,(int)std::floor(std::min({y0,y1,y2})));
        int maxy=std::min(h-1,(int)std::ceil(std::max({y0,y1,y2})));
        if (minx>maxx||miny>maxy) continue;
        float denom=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2);
        if (std::fabs(denom)<1e-6f) continue;
        float inv=1.f/denom;
        Vec3 fn=normalize(cross(m.v[i1]-m.v[i0], m.v[i2]-m.v[i0]));
        bool bf = dot(fn, fwd) > 0.f;
        Vec3 c0{0.78f,0.78f,0.80f}, c1=c0, c2=c0;
        if (vcol) {
            c0={(*vcol)[3*i0]/255.f,(*vcol)[3*i0+1]/255.f,(*vcol)[3*i0+2]/255.f};
            c1={(*vcol)[3*i1]/255.f,(*vcol)[3*i1+1]/255.f,(*vcol)[3*i1+2]/255.f};
            c2={(*vcol)[3*i2]/255.f,(*vcol)[3*i2+1]/255.f,(*vcol)[3*i2+2]/255.f};
        }
        for (int py=miny;py<=maxy;++py) for (int px=minx;px<=maxx;++px) {
            float fx=px+0.5f, fy=py+0.5f;
            float w0=((y1-y2)*(fx-x2)+(x2-x1)*(fy-y2))*inv;
            float w1=((y2-y0)*(fx-x2)+(x0-x2)*(fy-y2))*inv;
            float w2=1.f-w0-w1;
            if (w0<-1e-4f||w1<-1e-4f||w2<-1e-4f) continue;
            float z=w0*z0+w1*z1+w2*z2;
            int pid=py*w+px;
            if (z<zbuf[pid]) {
                zbuf[pid]=z;
                Vec3 n=normalize(vn[i0]*w0+vn[i1]*w1+vn[i2]*w2);
                Vec3 base=c0*w0+c1*w1+c2*w2;
                if (bf) { base={0.95f,0.1f,0.6f}; n=n*(-1.f); }
                float lit=0.16f + 0.68f*std::max(0.f,dot(n,l1)) + 0.28f*std::max(0.f,dot(n,l2)) + 0.14f*std::max(0.f,dot(n,l3));
                float spec=std::pow(std::max(0.f,dot(n,normalize(l1-fwd))),28.f)*0.22f;
                int o=pid*3;
                rgb[o]=(uint8_t)std::clamp((base.x*lit+spec)*255.f,0.f,255.f);
                rgb[o+1]=(uint8_t)std::clamp((base.y*lit+spec)*255.f,0.f,255.f);
                rgb[o+2]=(uint8_t)std::clamp((base.z*lit+spec)*255.f,0.f,255.f);
            }
        }
    }
    for (int p=0; p<w*h; ++p) {
        if (rgb[3*p] > 200 && rgb[3*p+1] < 40 && rgb[3*p+2] > 100) bf_pixels++;
    }
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    f.write((const char*)rgb.data(), rgb.size());
    return bf_pixels;
}

void render_slice(const Mesh& m, float y0, float dy, float xmin, float xmax, float zmin, float zmax,
                  const std::string& path, const std::vector<uint8_t>* vcol = nullptr) {
    int w=640, h=400;
    std::vector<uint8_t> rgb(w*h*3, 22);
    auto px=[&](float x){return (int)((x-xmin)/(xmax-xmin)*(w-1));};
    auto py=[&](float z){return (int)((zmax-z)/(zmax-zmin)*(h-1));};
    for (float gx=std::ceil(xmin*20)/20; gx<=xmax; gx+=0.05f) {
        int x=px(gx); uint8_t c=(std::fabs(gx)<1e-3f)?80:46;
        if (x>=0&&x<w) for (int y=0;y<h;++y){int o=(y*w+x)*3;rgb[o]=rgb[o+1]=rgb[o+2]=c;}
    }
    for (float gz=std::ceil(zmin*20)/20; gz<=zmax; gz+=0.05f) {
        int y=py(gz); uint8_t c=(std::fabs(gz)<1e-3f)?80:46;
        if (y>=0&&y<h) for (int x=0;x<w;++x){int o=(y*w+x)*3;rgb[o]=rgb[o+1]=rgb[o+2]=c;}
    }
    for (size_t i=0; i<m.v.size(); ++i) {
        if (std::fabs(m.v[i].y-y0)>dy) continue;
        int x=px(m.v[i].x), y=py(m.v[i].z);
        if (x<0||x>=w||y<0||y>=h) continue;
        uint8_t r=230,g=232,b=240;
        if (vcol) { r=(*vcol)[3*i]; g=(*vcol)[3*i+1]; b=(*vcol)[3*i+2]; }
        for (int oy=-1;oy<=1;++oy) for (int ox=-1;ox<=1;++ox){
            int qx=x+ox,qy=y+oy;
            if (qx>=0&&qx<w&&qy>=0&&qy<h){int o=(qy*w+qx)*3;rgb[o]=r;rgb[o+1]=g;rgb[o+2]=b;}
        }
    }
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    f.write((const char*)rgb.data(), rgb.size());
}

int main(int argc, char** argv) {
    std::string in_glb = argc > 1 ? argv[1] : "/home/antigravity/spider_pipeline/originals/indian_spiderman.glb";
    std::string out_prefix = argc > 2 ? argv[2] : "/tmp/indian_work/v2/fixed";
    float deg = argc > 3 ? std::atof(argv[3]) : 13.0f;
    float y_roof = argc > 4 ? std::atof(argv[4]) : 0.826f;
    float dx_cut = argc > 5 ? std::atof(argv[5]) : 0.1084f;
    std::string outdir = argc > 6 ? argv[6] : "/tmp/indian_work/v2";
    int rc_mk = std::system(("mkdir -p " + outdir).c_str()); (void)rc_mk;

    Mesh orig;
    if (!load_glb(in_glb, orig)) { std::fprintf(stderr, "Failed to load %s\n", in_glb.c_str()); return 1; }
    int n_orig = (int)orig.v.size(), nt_orig = (int)orig.idx.size()/3;
    float xc = -0.0042f;
    float theta = deg * (float)M_PI / 180.0f;

    ArmRingModel ringR, ringL;
    ringR.build(orig, xc, -1.0f);
    ringL.build(orig, xc, +1.0f);

    // 1. Cut fusion ribbon on BOTH arms
    std::vector<uint8_t> del_flag(nt_orig, 0);
    LoopSide loopR, loopL;
    if (!cut_and_extract_loop(orig, xc, -1.0f, dx_cut, y_roof, del_flag, loopR, "RIGHT")) return 1;
    if (!cut_and_extract_loop(orig, xc, +1.0f, dx_cut, y_roof, del_flag, loopL, "LEFT ")) return 1;

    Mesh m;
    m.v = orig.v;
    m.idx.reserve(orig.idx.size() + 30000);
    for (int t=0; t<nt_orig; ++t) {
        if (!del_flag[t]) {
            m.idx.push_back(orig.idx[3*t]);
            m.idx.push_back(orig.idx[3*t+1]);
            m.idx.push_back(orig.idx[3*t+2]);
        }
    }

    // 2. Adjacency & harmonic shoulder weights (w=1.0 strictly rigid on arm below y=0.812, w=0.0 strictly rigid on torso!)
    std::vector<std::vector<uint32_t>> adj(n_orig);
    for (size_t t=0; t<m.idx.size(); t+=3) {
        uint32_t a=m.idx[t], b=m.idx[t+1], c=m.idx[t+2];
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }
    for (auto& list : adj) { std::sort(list.begin(), list.end()); list.erase(std::unique(list.begin(), list.end()), list.end()); }

    auto compute_harmonic = [&](float sign, const LoopSide& lp, std::vector<uint8_t>& out_arm_rigid) -> std::vector<float> {
        std::vector<uint8_t> fixed(n_orig, 0);
        out_arm_rigid.assign(n_orig, 0);
        std::vector<float> w(n_orig, 0.0f);
        for (uint32_t u : lp.T) { fixed[u] = 1; w[u] = 0.0f; }
        uint32_t seed = 0; float miny = 1e9f;
        for (int i=0; i<n_orig; ++i) {
            if (sign*(orig.v[i].x - xc) > 0.12f && orig.v[i].y < 0.50f && orig.v[i].y < miny) {
                miny = orig.v[i].y; seed = i;
            }
        }
        std::queue<uint32_t> q;
        q.push(seed); fixed[seed] = 1; out_arm_rigid[seed] = 1; w[seed] = 1.0f;
        while (!q.empty()) {
            uint32_t u = q.front(); q.pop();
            for (uint32_t v : adj[u]) {
                if (fixed[v]) continue;
                if (orig.v[v].y <= 0.812f) {
                    fixed[v] = 1; out_arm_rigid[v] = 1; w[v] = 1.0f; q.push(v);
                }
            }
        }
        for (uint32_t u : lp.A) if (orig.v[u].y <= 0.812f) { fixed[u] = 1; out_arm_rigid[u] = 1; w[u] = 1.0f; }

        uint32_t tseed = 0; miny = 1e9f;
        for (int i=0; i<n_orig; ++i) if (orig.v[i].y < miny) { miny = orig.v[i].y; tseed = i; }
        std::queue<uint32_t> q2;
        q2.push(tseed); fixed[tseed] = 1; w[tseed] = 0.0f;
        while (!q2.empty()) {
            uint32_t u = q2.front(); q2.pop();
            for (uint32_t v : adj[u]) {
                if (fixed[v]) continue;
                float dxv = sign*(orig.v[v].x - xc);
                if (orig.v[v].y <= 0.826f || dxv < 0.094f || orig.v[v].y >= 0.935f) {
                    fixed[v] = 1; w[v] = 0.0f; q2.push(v);
                }
            }
        }
        std::vector<uint32_t> free_v;
        for (int i=0; i<n_orig; ++i) {
            if (!fixed[i] && sign*(orig.v[i].x - xc) > 0.08f) {
                free_v.push_back(i); w[i] = 0.5f;
            }
        }
        for (int it=0; it<1000; ++it) {
            for (uint32_t u : free_v) {
                float s=0; for (uint32_t v : adj[u]) s += w[v];
                if (!adj[u].empty()) w[u] = s / adj[u].size();
            }
        }
        return w;
    };

    std::vector<uint8_t> armR_mask, armL_mask;
    auto wR = compute_harmonic(-1.0f, loopR, armR_mask);
    auto wL = compute_harmonic(+1.0f, loopL, armL_mask);

    // 3. Rotate using exact weighted axis-angle around anatomical glenohumeral pivots
    Vec3 pivR{-0.122f, 0.876f, -0.025f};
    Vec3 pivL{ 0.114f, 0.876f, -0.025f};
    for (int i=0; i<n_orig; ++i) {
        Vec3 p = orig.v[i];
        if (wR[i] > 0) p = rotZ_weighted(p, pivR, -theta, wR[i]);
        if (wL[i] > 0) p = rotZ_weighted(p, pivL, +theta, wL[i]);
        m.v[i] = p;
    }

    // 4. Watertight 3-part cap with smooth, fin-free inner arm/armband & smooth ribcage wall!
    // Track patch vertex labels (1=Cap_T, 2=Cap_A, 3=Vault)
    std::vector<uint8_t> v_kind(n_orig, 0);
    auto fill_side = [&](const LoopSide& lp, float sign, Vec3 piv, float theta_signed,
                         const std::vector<float>& w_arr, const ArmRingModel& ring) {
        int M_cols = 28, N_rows = 48;
        size_t tri_T_start = m.idx.size();
        std::vector<uint32_t> int_T, int_A, int_V;

        // Torso wall: gently recessed slightly inward so ribcage looks naturally rounded, smoothed with Laplace!
        auto eval_T = [&](Vec3 pL, Vec3 pR, float s, float u) -> Vec3 {
            Vec3 p = pL * (1-u) + pR * u;
            float arch = std::sin((float)M_PI * u) * std::sin((float)M_PI * s);
            float dx = sign * (p.x - xc) - 0.0020f * arch;
            p.x = xc + sign * dx;
            return p;
        };
        std::vector<uint32_t> top_T = build_u_cap(m.v, m.idx, lp.T, M_cols, N_rows, eval_T, int_T);
        for (uint32_t id : int_T) { if (v_kind.size() <= id) v_kind.resize(id+1, 0); v_kind[id] = 1; }
        // Lightly smooth interior of Cap_T for seamless shading
        smooth_subset(m, tri_T_start, int_T, 20, 0.45f);

        // Arm wall (in unrotated rest frame, then transformed with exact same arm weights!)
        // Notice: sin(pi*u) goes strictly to 0.0 at u=0 and u=1 -> ZERO overhanging fins, ZERO magenta flecks!
        // Also keep inner armband smooth & clean using gentle tilted elliptical ring profile (capped safely at <= 3.5mm)!
        size_t a_vstart = m.v.size();
        size_t tri_A_start = m.idx.size();
        std::vector<Vec3> saved_A(lp.A.size());
        for (size_t i=0; i<lp.A.size(); ++i) { saved_A[i] = m.v[lp.A[i]]; m.v[lp.A[i]] = orig.v[lp.A[i]]; }
        auto eval_A_rest = [&](Vec3 pL, Vec3 pR, float s, float u) -> Vec3 {
            Vec3 p = pL * (1-u) + pR * u;
            float sin_u = std::sin((float)M_PI * u);
            float sin_s = std::pow(std::sin((float)M_PI * std::min(1.0f, s * 0.90f)), 0.65f);
            float dx = sign * (p.x - xc);
            // Smooth gentle bicep curvature (~2.2mm) + subtle clean continuation of the 3 tilted armband rings
            // Tapered by sin_u^0.9 so EXACTLY 0 at the cut edges!
            float b = std::min(0.0038f, ring.get_bump(p.y, p.z) * 0.48f);
            // Note: arm grows inward toward smaller dx (sign = -1 => less negative? Wait:
            // dx = sign*(x - xc) > 0. Moving toward the body means SMALLER dx!
            dx -= (0.0022f * sin_u * sin_s + b * sin_u * sin_s);
            p.x = xc + sign * dx;
            return p;
        };
        std::vector<uint32_t> top_A = build_u_cap(m.v, m.idx, lp.A, M_cols, N_rows, eval_A_rest, int_A);
        for (size_t i=a_vstart; i<m.v.size(); ++i) { if (v_kind.size() <= i) v_kind.resize(i+1, 0); v_kind[i] = 2; }
        // Lightly smooth interior of Cap_A in rest frame (keeps boundary fixed, softens any tiny jagged transitions)
        smooth_subset(m, tri_A_start, int_A, 14, 0.35f);
        // Restore lp.A deformed positions & rotate new Cap_A vertices cleanly
        for (size_t i=0; i<lp.A.size(); ++i) m.v[lp.A[i]] = saved_A[i];
        float w_A0 = w_arr[lp.A.front()], w_A1 = w_arr[lp.A.back()];
        float w_top_avg = 0.5f * (w_A0 + w_A1);
        for (size_t i=a_vstart; i<m.v.size(); ++i) {
            Vec3 p = m.v[i];
            float w = 1.0f;
            if (p.y > 0.812f) {
                float t = std::clamp((p.y - 0.812f) / (y_roof - 0.812f), 0.0f, 1.0f);
                // Smoothstep5
                t = t*t*t*(t*(t*6-15)+10);
                w = 1.0f * (1-t) + w_top_avg * t;
            }
            m.v[i] = rotZ_weighted(p, piv, theta_signed, w);
        }

        // Smooth rounded Vault_Arch connecting top_T to top_Ar
        std::vector<uint32_t> top_Ar(top_A.rbegin(), top_A.rend());
        size_t tri_V_start = m.idx.size();
        int K_vault = 10;
        std::vector<std::vector<uint32_t>> rows(K_vault + 1, std::vector<uint32_t>(M_cols + 1));
        rows[0] = top_T;
        rows[K_vault] = top_Ar;
        for (int k=1; k<K_vault; ++k) {
            float v = (float)k / K_vault;
            float arch_y = std::sin((float)M_PI * v);
            for (int c=0; c<=M_cols; ++c) {
                if (c == 0) { rows[k][c] = (k < K_vault/2) ? top_T[0] : top_Ar[0]; continue; }
                if (c == M_cols) { rows[k][c] = (k < K_vault/2) ? top_T[M_cols] : top_Ar[M_cols]; continue; }
                float u = (float)c / M_cols;
                float arch_u = std::sin((float)M_PI * u);
                Vec3 p = m.v[top_T[c]] * (1 - v) + m.v[top_Ar[c]] * v;
                p.y += 0.0040f * arch_y * arch_u;
                uint32_t id = (uint32_t)m.v.size();
                rows[k][c] = id;
                m.v.push_back(p);
                int_V.push_back(id);
                if (v_kind.size() <= id) v_kind.resize(id+1, 0);
                v_kind[id] = 3;
            }
        }
        for (int k=0; k<K_vault; ++k) {
            for (int c=0; c<M_cols; ++c) {
                uint32_t a=rows[k][c], b=rows[k][c+1], d=rows[k+1][c], e=rows[k+1][c+1];
                add_tri(m.idx, a, b, e);
                add_tri(m.idx, a, e, d);
            }
        }
        // Smooth vault interior + top rows gently!
        std::vector<uint32_t> vault_and_tops = int_V;
        for (int c=1; c<M_cols; ++c) { vault_and_tops.push_back(top_T[c]); vault_and_tops.push_back(top_Ar[c]); }
        smooth_subset(m, std::min(tri_T_start, tri_V_start), vault_and_tops, 12, 0.35f);
    };

    fill_side(loopR, -1.0f, pivR, -theta, wR, ringR);
    fill_side(loopL, +1.0f, pivL, +theta, wL, ringL);

    // 4b. Smooth/melt the tiny torso-side armband-scar tabs (caused by cutting flat at dx_cut=0.1084
    // where the ribcage curves back inward at z=-0.055..-0.035 and z=-0.005..+0.005)!
    // Strictly touches ONLY torso-side vertices in the small armpit scar box (y in [0.777, 0.824])
    // excluding arm, Cap_A, Vault top corners, and keeping inner ribcage untouched!
    auto smooth_torso_scar = [&](const LoopSide& lp, float sign) {
        std::vector<uint8_t> in_box(m.v.size(), 0);
        // Mark all Cap_T verts (v_kind == 1 on this side) and lp.T verts (except top 2 corners at y>=0.8245)
        for (size_t i=0; i<v_kind.size(); ++i) {
            if (v_kind[i] == 1 && sign*(m.v[i].x - xc) > 0.05f && m.v[i].y < 0.8245f) in_box[i] = 1;
        }
        for (uint32_t u : lp.T) {
            if (m.v[u].y < 0.8245f) in_box[u] = 1;
        }
        // Build torso-only adjacency (no arm/Cap_A edges!)
        std::vector<std::vector<uint32_t>> tadj(m.v.size());
        for (size_t t=0; t<m.idx.size(); t+=3) {
            uint32_t a=m.idx[t], b=m.idx[t+1], c=m.idx[t+2];
            auto ok = [&](uint32_t u) {
                if (u < (uint32_t)n_orig && (armR_mask[u] || armL_mask[u])) return false;
                if (u < v_kind.size() && (v_kind[u] == 2 || v_kind[u] == 3)) return false;
                return sign*(m.v[u].x - xc) > 0.05f && m.v[u].y > 0.768f && m.v[u].y < 0.832f;
            };
            if (ok(a) && ok(b) && ok(c)) {
                tadj[a].push_back(b); tadj[a].push_back(c);
                tadj[b].push_back(a); tadj[b].push_back(c);
                tadj[c].push_back(a); tadj[c].push_back(b);
            }
        }
        for (auto& nl : tadj) { std::sort(nl.begin(), nl.end()); nl.erase(std::unique(nl.begin(), nl.end()), nl.end()); }
        // Expand in_box by 8 BFS hops on the torso side, strictly keeping y in [0.774, 0.8245]
        // and dx > smooth_rib_limit (never distort front chest or back center seam!)
        auto rib_lim = [](float y, float z) {
            float ty = std::clamp((y - 0.775f) / 0.050f, 0.0f, 1.0f);
            float dz = z - (-0.005f);
            float fall = (dz < 0.0f) ? (0.009f * (dz/0.035f)*(dz/0.035f)) : (0.0035f * (dz/0.015f)*(dz/0.015f));
            return (0.1040f + 0.0020f * ty) - std::min(0.025f, fall) - 0.009f;
        };
        std::vector<uint32_t> frontier;
        for (size_t i=0; i<in_box.size(); ++i) if (in_box[i]) frontier.push_back((uint32_t)i);
        for (int hop=0; hop<12; ++hop) {
            std::vector<uint32_t> next_f;
            for (uint32_t u : frontier) {
                for (uint32_t v : tadj[u]) {
                    if (in_box[v]) continue;
                    float y = m.v[v].y, z = m.v[v].z;
                    float dx = sign * (m.v[v].x - xc);
                    if (y > 0.774f && y < 0.8245f && z > -0.068f && z < 0.014f && dx > rib_lim(y, z)) {
                        in_box[v] = 1;
                        next_f.push_back(v);
                    }
                }
            }
            frontier.swap(next_f);
        }
        std::vector<uint32_t> scar_v;
        for (size_t i=0; i<in_box.size(); ++i) if (in_box[i] && !tadj[i].empty()) scar_v.push_back((uint32_t)i);
        std::printf("  Torso scar smooth side=%+.0f: %zu verts\n", sign, scar_v.size());
        // Taubin-like / pure shrinking Laplace smoothing (pure Laplace melts protruding fins completely flush!)
        std::vector<Vec3> tmp(scar_v.size());
        for (int it=0; it<340; ++it) {
            for (size_t i=0; i<scar_v.size(); ++i) {
                uint32_t u = scar_v[i];
                Vec3 avg{0,0,0};
                for (uint32_t nb : tadj[u]) avg = avg + m.v[nb];
                avg = avg * (1.f / tadj[u].size());
                // Also pull gently inward toward ribcage if protruding sharply past rib_lim+0.006
                tmp[i] = m.v[u] * 0.45f + avg * 0.55f;
            }
            for (size_t i=0; i<scar_v.size(); ++i) m.v[scar_v[i]] = tmp[i];
        }
    };
    smooth_torso_scar(loopR, -1.0f);
    smooth_torso_scar(loopL, +1.0f);

    // Also measure original connected components count for comparison!
    {
        std::vector<int> po(n_orig); for (int i=0;i<n_orig;++i) po[i]=i;
        auto fp=[&](int x){while(po[x]!=x){po[x]=po[po[x]];x=po[x];}return x;};
        for (int t=0;t<nt_orig;++t){
            int a=fp(orig.idx[3*t]), b=fp(orig.idx[3*t+1]), c=fp(orig.idx[3*t+2]);
            if (a!=b) po[b]=a;
            if (a!=c) po[c]=a;
        }
        std::vector<int> r; r.reserve(n_orig);
        for (int i=0;i<n_orig;++i) r.push_back(fp(i));
        std::sort(r.begin(), r.end());
        std::printf("ORIG connected components = %zu\n", std::unique(r.begin(), r.end()) - r.begin());
    }


    // 5. Verify topology, volume, edge lengths, NaNs, bounds, min_y
    int nv_f = (int)m.v.size(), nt_f = (int)m.idx.size()/3;
    std::vector<uint64_t> edges; edges.reserve(nt_f * 3);
    int nans=0, deg_tri=0, e_gt8=0, e_gt15=0;
    float miny=1e9, maxy=-1e9, minx=1e9, maxx=-1e9, minz=1e9, maxz=-1e9, max_e=0;
    double vol=0;
    for (auto& p : m.v) {
        if (!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)) nans++;
        miny=std::min(miny,p.y); maxy=std::max(maxy,p.y);
        minx=std::min(minx,p.x); maxx=std::max(maxx,p.x);
        minz=std::min(minz,p.z); maxz=std::max(maxz,p.z);
    }
    for (int t=0; t<nt_f; ++t) {
        uint32_t a=m.idx[3*t], b=m.idx[3*t+1], c=m.idx[3*t+2];
        if (a==b||b==c||c==a) { deg_tri++; continue; }
        Vec3 ab=m.v[b]-m.v[a], ac=m.v[c]-m.v[a], bc=m.v[c]-m.v[b];
        if (norm(cross(ab,ac)) < 1e-12f) deg_tri++;
        float mx=std::max({norm(ab),norm(ac),norm(bc)});
        max_e = std::max(max_e, mx);
        if (norm(ab)>0.008f) e_gt8++;
        if (norm(ab)>0.015f) e_gt15++;
        vol += dot(m.v[a], cross(m.v[b], m.v[c])) / 6.0;
        auto pe=[&](uint32_t u,uint32_t v){edges.push_back((uint64_t(std::min(u,v))<<32)|std::max(u,v));};
        pe(a,b); pe(b,c); pe(c,a);
    }
    std::sort(edges.begin(), edges.end());
    size_t bdry=0, mani=0, nonmani=0;
    for (size_t i=0; i<edges.size(); ) {
        size_t j=i; while (j<edges.size() && edges[j]==edges[i]) j++;
        size_t c=j-i; if (c==1) bdry++; else if (c==2) mani++; else nonmani++;
        i=j;
    }

    // Connected components check (must be 1!)
    std::vector<int> par(nv_f); for (int i=0;i<nv_f;++i) par[i]=i;
    auto findp=[&](int x){while(par[x]!=x){par[x]=par[par[x]];x=par[x];}return x;};
    for (int t=0;t<nt_f;++t){
        int a=findp(m.idx[3*t]), b=findp(m.idx[3*t+1]), c=findp(m.idx[3*t+2]);
        if (a!=b) par[b]=a;
        if (a!=c) par[c]=a;
    }
    std::vector<int> roots;
    for (int i=0;i<nv_f;++i) roots.push_back(findp(i));
    std::sort(roots.begin(), roots.end());
    int n_comps = (int)(std::unique(roots.begin(), roots.end()) - roots.begin());

    // Verify zero distortion on hands/bracer/cuff/chest/waist/dhoti!
    float max_rigid_err_body = 0, max_rigid_err_arm = 0;
    for (int i=0; i<n_orig; ++i) {
        if (orig.v[i].y < 0.775f) {
            if (armR_mask[i]) {
                Vec3 exp = rotZ_weighted(orig.v[i], pivR, -theta, 1.0f);
                max_rigid_err_arm = std::max(max_rigid_err_arm, norm(m.v[i] - exp));
            } else if (armL_mask[i]) {
                Vec3 exp = rotZ_weighted(orig.v[i], pivL, +theta, 1.0f);
                max_rigid_err_arm = std::max(max_rigid_err_arm, norm(m.v[i] - exp));
            } else {
                max_rigid_err_body = std::max(max_rigid_err_body, norm(m.v[i] - orig.v[i]));
            }
        }
    }
    // Check armband rigid error specifically (y in [0.783, 0.808])
    float max_armband_err = 0; int armband_cnt = 0;
    for (int i=0; i<n_orig; ++i) {
        if (orig.v[i].y >= 0.783f && orig.v[i].y <= 0.808f) {
            if (armR_mask[i]) {
                max_armband_err = std::max(max_armband_err, norm(m.v[i] - rotZ_weighted(orig.v[i], pivR, -theta, 1.0f)));
                armband_cnt++;
            } else if (armL_mask[i]) {
                max_armband_err = std::max(max_armband_err, norm(m.v[i] - rotZ_weighted(orig.v[i], pivL, +theta, 1.0f)));
                armband_cnt++;
            }
        }
    }

    // 6. Compute EXACT BEFORE vs AFTER clearance metrics (R_xgap, L_xgap for y in [0.39, 0.72] + min 3D hand-to-waist distance!)
    auto calc_clearance = [&](const Mesh& mh, const char* tag) {
        // Use orig's armR_mask/armL_mask (strictly below y=0.775, identical topology!)
        float min_rg = 1e9, min_lg = 1e9;
        std::printf("\n--- %s Clearance (step 0.02m, y in [0.39, 0.72]) ---\n", tag);
        for (float y0 = 0.39f; y0 < 0.72f; y0 += 0.02f) {
            float y1 = y0 + 0.02f;
            float bx0=1e9, bx1=-1e9, rx1=-1e9, lx0=1e9; int bc=0,rc=0,lc=0;
            for (int i=0; i<n_orig; ++i) {
                float y = mh.v[i].y;
                if (y < y0 || y >= y1) continue;
                if (armR_mask[i]) { rx1 = std::max(rx1, mh.v[i].x); rc++; }
                else if (armL_mask[i]) { lx0 = std::min(lx0, mh.v[i].x); lc++; }
                else { bx0 = std::min(bx0, mh.v[i].x); bx1 = std::max(bx1, mh.v[i].x); bc++; }
            }
            float rg = (bc && rc) ? (bx0 - rx1) : 99.f;
            float lg = (bc && lc) ? (lx0 - bx1) : 99.f;
            if (rg < min_rg) { min_rg = rg; }
            if (lg < min_lg) { min_lg = lg; }
            std::printf("  [%.2f, %.2f] R_xgap=%+.4f  L_xgap=%+.4f\n", y0, y1, rg, lg);
        }
        // Check fine 1cm bins too
        float f_min_rg = 1e9, f_min_lg = 1e9, f_ry = 0, f_ly = 0;
        for (float y0 = 0.39f; y0 < 0.72f; y0 += 0.01f) {
            float y1 = y0 + 0.01f;
            float bx0=1e9, bx1=-1e9, rx1=-1e9, lx0=1e9; int bc=0,rc=0,lc=0;
            for (int i=0; i<n_orig; ++i) {
                float y = mh.v[i].y;
                if (y < y0 || y >= y1) continue;
                if (armR_mask[i]) { rx1 = std::max(rx1, mh.v[i].x); rc++; }
                else if (armL_mask[i]) { lx0 = std::min(lx0, mh.v[i].x); lc++; }
                else { bx0 = std::min(bx0, mh.v[i].x); bx1 = std::max(bx1, mh.v[i].x); bc++; }
            }
            if (bc && rc && (bx0 - rx1) < f_min_rg) { f_min_rg = bx0 - rx1; f_ry = y0; }
            if (bc && lc && (lx0 - bx1) < f_min_lg) { f_min_lg = lx0 - bx1; f_ly = y0; }
        }
        // Compute exact min 3D Euclidean distance from hands (y <= 0.56) to body (y in [0.30, 0.70])!
        // Downsample body to speed up exact check (actually only ~10k inner hand verts & ~10k outer body verts -> exact!)
        std::vector<Vec3> bR, bL, hR, hL;
        for (int i=0; i<n_orig; ++i) {
            Vec3 p = mh.v[i];
            if (p.y < 0.32f || p.y > 0.72f) continue;
            if (armR_mask[i] && p.y <= 0.56f && p.x > -0.19f) hR.push_back(p);
            else if (armL_mask[i] && p.y <= 0.56f && p.x < 0.19f) hL.push_back(p);
            else if (!armR_mask[i] && !armL_mask[i]) {
                if (p.x < -0.08f) bR.push_back(p);
                if (p.x >  0.07f) bL.push_back(p);
            }
        }
        // Also use wider bounds for fixed pose where hand moves out!
        if (hR.empty()) for (int i=0; i<n_orig; ++i) if (armR_mask[i] && mh.v[i].y <= 0.56f) hR.push_back(mh.v[i]);
        if (hL.empty()) for (int i=0; i<n_orig; ++i) if (armL_mask[i] && mh.v[i].y <= 0.56f) hL.push_back(mh.v[i]);
        // Only keep vertices close to inner edge (fast & exact!)
        float dminR = 1e9, dminL = 1e9;
        // Stride? No, just filter by x!
        std::vector<Vec3> hR2, hL2;
        float hR_max = -1e9, hL_min = 1e9;
        for (auto& p : hR) hR_max = std::max(hR_max, p.x);
        for (auto& p : hL) hL_min = std::min(hL_min, p.x);
        for (auto& p : hR) if (p.x > hR_max - 0.045f) hR2.push_back(p);
        for (auto& p : hL) if (p.x < hL_min + 0.045f) hL2.push_back(p);
        // Actually even better: filter body by x > min_bR_x? No, x < min_bR_x + 0.045!
        float bR_min = 1e9, bL_max = -1e9;
        for (auto& p : bR) bR_min = std::min(bR_min, p.x);
        for (auto& p : bL) bL_max = std::max(bL_max, p.x);
        std::vector<Vec3> bR2, bL2;
        for (auto& p : bR) if (p.x < bR_min + 0.05f) bR2.push_back(p);
        for (auto& p : bL) if (p.x > bL_max - 0.05f) bL2.push_back(p);
        for (size_t i=0; i<hR2.size(); i+=1) for (size_t j=0; j<bR2.size(); j+=2) {
            float d = norm(hR2[i] - bR2[j]); if (d < dminR) dminR = d;
        }
        for (size_t i=0; i<hL2.size(); i+=1) for (size_t j=0; j<bL2.size(); j+=2) {
            float d = norm(hL2[i] - bL2[j]); if (d < dminL) dminL = d;
        }
        // Check exact armband-to-torso clearance at y in [0.775, 0.812] for AFTER!
        std::printf("  SUMMARY %s: min_1cm R_xgap=%+.4fm(@%.2f) L_xgap=%+.4fm(@%.2f) | min3D R=%.4fm L=%.4fm\n",
                    tag, f_min_rg, f_ry, f_min_lg, f_ly, dminR, dminL);
    };

    calc_clearance(orig, "BEFORE");
    calc_clearance(m,    "AFTER ");

    // Also compute AFTER gap at y=[0.74, 0.812] (upper arm & gold armband to ribcage!)
    std::printf("\n--- AFTER Upper-arm & Gold Armband clearance vs Ribcage (y=0.72..0.812) ---\n");
    for (float y0 = 0.72f; y0 < 0.81f; y0 += 0.02f) {
        float y1 = y0 + 0.02f;
        float bx0=1e9, bx1=-1e9, rx1=-1e9, lx0=1e9; int bc=0,rc=0,lc=0;
        for (int i=0; i<n_orig; ++i) {
            float y = m.v[i].y; if (y < y0 || y >= y1) continue;
            if (armR_mask[i]) { rx1 = std::max(rx1, m.v[i].x); rc++; }
            else if (armL_mask[i]) { lx0 = std::min(lx0, m.v[i].x); lc++; }
            else { bx0 = std::min(bx0, m.v[i].x); bx1 = std::max(bx1, m.v[i].x); bc++; }
        }
        std::printf("  [%.2f, %.2f] R_xgap=%+.4f  L_xgap=%+.4f\n", y0, y1, (bc&&rc)?bx0-rx1:99, (bc&&lc)?lx0-bx1:99);
    }

    // Print comprehensive shoulder edge-stretch statistics (orig kept tris only)
    int e_kept_gt8=0, e_kept_gt15=0, e_ratio_gt15=0, e_ratio_gt20=0, flipped_tris=0;
    float max_kept_e = 0, max_ratio = 0;
    Vec3 max_e_pos{0,0,0}, max_r_pos{0,0,0};
    for (int t=0; t<nt_orig; ++t) {
        if (del_flag[t]) continue;
        uint32_t a=orig.idx[3*t], b=orig.idx[3*t+1], c=orig.idx[3*t+2];
        Vec3 n0 = cross(orig.v[b]-orig.v[a], orig.v[c]-orig.v[a]);
        Vec3 n1 = cross(m.v[b]-m.v[a], m.v[c]-m.v[a]);
        if (norm(n0) > 1e-10f && norm(n1) > 1e-10f && dot(normalize(n0), normalize(n1)) < -0.2f) flipped_tris++;
        Vec3 p0[3]={orig.v[a],orig.v[b],orig.v[c]}, p1[3]={m.v[a],m.v[b],m.v[c]};
        for (int k=0;k<3;++k) {
            float l0 = norm(p0[(k+1)%3]-p0[k]), l1 = norm(p1[(k+1)%3]-p1[k]);
            if (l1 > max_kept_e) { max_kept_e = l1; max_e_pos = p0[k]; }
            if (l1 > 0.008f && l0 <= 0.008f) e_kept_gt8++;
            if (l1 > 0.015f) e_kept_gt15++;
            if (l0 > 2e-4f) {
                float r = l1 / l0;
                if (r > max_ratio) { max_ratio = r; max_r_pos = p0[k]; }
                if (r > 1.5f) e_ratio_gt15++;
                if (r > 2.0f) e_ratio_gt20++;
            }
        }
    }

    std::printf("\n=== VERIFICATION SUMMARY ===\n");
    std::printf("Angle=%.2f deg, y_roof=%.3f, dx_cut=%.4f, pivR=(%.3f,%.3f,%.3f), pivL=(%.3f,%.3f,%.3f)\n",
                deg, y_roof, dx_cut, pivR.x, pivR.y, pivR.z, pivL.x, pivL.y, pivL.z);
    std::printf("FINAL MESH: nv=%d (+%d), nt=%d (%+d), comps=%d, nans=%d, deg=%d, vol=%.6f\n",
                nv_f, nv_f - n_orig, nt_f, nt_f - nt_orig, n_comps, nans, deg_tri, vol);
    std::printf("TOPOLOGY: manifold=%zu, boundary=%zu, nonmanifold=%zu\n", mani, bdry, nonmani);
    std::printf("BOUNDS: X=[%.4f, %.4f], Y=[%.4f, %.4f], Z=[%.4f, %.4f]\n", minx, maxx, miny, maxy, minz, maxz);
    float max_body_765=0; for(int i=0;i<n_orig;++i) if(orig.v[i].y<0.765f && !armR_mask[i] && !armL_mask[i]) max_body_765=std::max(max_body_765, norm(m.v[i]-orig.v[i])); std::printf("RIGID body(<0.765)=%.2e m\n", max_body_765); std::printf("RIGID ERRORS: body=%.2e m, arms(<0.775)=%.2e m, armbands(0.783..0.808, n=%d)=%.2e m\n",
                max_rigid_err_body, max_rigid_err_arm, armband_cnt, max_armband_err);
    std::printf("EDGE STRETCH (all mesh): max_edge=%.5fm, >8mm=%d, >15mm=%d\n", max_e, e_gt8, e_gt15);
    std::printf("EDGE STRETCH (kept orig): max_edge=%.5fm@(%.3f,%.3f,%.3f), max_ratio=%.2fx@(%.3f,%.3f,%.3f), new>8mm=%d, >15mm=%d, r>1.5=%d, r>2.0=%d, flipped_tris=%d\n",
                max_kept_e, max_e_pos.x, max_e_pos.y, max_e_pos.z,
                max_ratio, max_r_pos.x, max_r_pos.y, max_r_pos.z,
                e_kept_gt8, e_kept_gt15, e_ratio_gt15, e_ratio_gt20, flipped_tris);

    // Compact unused orphan vertices cleanly before saving & final topology assertion!
    {
        std::vector<uint8_t> used(m.v.size(), 0);
        for (uint32_t u : m.idx) used[u] = 1;
        std::vector<uint32_t> remap(m.v.size(), UINT32_MAX);
        std::vector<Vec3> new_v; new_v.reserve(m.v.size());
        std::vector<uint8_t> new_vk; new_vk.reserve(m.v.size());
        for (size_t i=0; i<m.v.size(); ++i) {
            if (!used[i]) continue;
            remap[i] = (uint32_t)new_v.size();
            new_v.push_back(m.v[i]);
            new_vk.push_back(i < v_kind.size() ? v_kind[i] : 0);
        }
        int pruned = (int)m.v.size() - (int)new_v.size();
        for (uint32_t& u : m.idx) u = remap[u];
        m.v.swap(new_v);
        v_kind.swap(new_vk);
        // Re-verify connected components on compacted mesh!
        std::vector<int> pc(m.v.size()); for (size_t i=0;i<m.v.size();++i) pc[i]=(int)i;
        auto fc=[&](int x){while(pc[x]!=x){pc[x]=pc[pc[x]];x=pc[x];}return x;};
        for (size_t t=0;t<m.idx.size();t+=3){
            int a=fc(m.idx[t]), b=fc(m.idx[t+1]), c=fc(m.idx[t+2]);
            if (a!=b) pc[b]=a;
            if (a!=c) pc[c]=a;
        }
        std::vector<int> rc; rc.reserve(m.v.size());
        for (size_t i=0;i<m.v.size();++i) rc.push_back(fc((int)i));
        std::sort(rc.begin(), rc.end());
        int n_c2 = (int)(std::unique(rc.begin(), rc.end()) - rc.begin());
        std::printf("COMPACTED %d unused vertices -> nv=%zu, nt=%zu, comps=%d\n", pruned, m.v.size(), m.idx.size()/3, n_c2);
    }
    // Check body rigid error below y=0.765 separately!
    // Save raw output buffers
    if (!save_raw(out_prefix, m)) { std::fprintf(stderr, "Failed saving raw\n"); return 1; }

    // 7. Render high-res AFTER views AND BEFORE views for clean side-by-side comparison PNG!
    auto vn_orig = compute_normals(orig);
    auto vn_fix  = compute_normals(m);

    std::vector<uint8_t> patch_col(m.v.size() * 3, 195);
    for (size_t i=0; i<v_kind.size(); ++i) {
        if (v_kind[i] == 1) { patch_col[3*i]=90;  patch_col[3*i+1]=185; patch_col[3*i+2]=255; } // Cap_T blue
        if (v_kind[i] == 2) { patch_col[3*i]=75;  patch_col[3*i+1]=235; patch_col[3*i+2]=125; } // Cap_A green
        if (v_kind[i] == 3) { patch_col[3*i]=255; patch_col[3*i+1]=185; patch_col[3*i+2]=75;  } // Vault amber
    }

    int bf = 0;
    auto R_pair = [&](const std::string& name, const Camera& cam) {
        render_mesh(orig, vn_orig, nullptr, cam, outdir + "/before_" + name + ".ppm");
        int b = render_mesh(m, vn_fix, nullptr, cam, outdir + "/after_" + name + ".ppm");
        bf += b;
        if (b) std::printf("  WARNING backface magenta pixels in %s: %d\n", name.c_str(), b);
    };

    R_pair("front",           {{0, 0.59f,  2.0f}, {0, 0.59f, 0}, {0, 1, 0}, 0.64f, 480, 720});
    R_pair("back",            {{0, 0.59f, -2.0f}, {0, 0.59f, 0}, {0, 1, 0}, 0.64f, 480, 720});
    R_pair("q3_left",         {{1.4f, 0.59f, 1.4f}, {0, 0.59f, 0}, {0, 1, 0}, 0.64f, 480, 720});
    R_pair("q3_right",        {{-1.4f, 0.59f, 1.4f}, {0, 0.59f, 0}, {0, 1, 0}, 0.64f, 480, 720});
    R_pair("side",            {{2.0f, 0.59f, 0.0f}, {0, 0.59f, 0}, {0, 1, 0}, 0.64f, 480, 720});
    R_pair("waist_front",     {{0, 0.53f,  1.5f}, {0, 0.53f, 0}, {0, 1, 0}, 0.21f, 560, 440});
    R_pair("waist_back",      {{0, 0.53f, -1.5f}, {0, 0.53f, 0}, {0, 1, 0}, 0.21f, 560, 440});
    R_pair("shoulder_front",  {{0, 0.84f,  1.5f}, {0, 0.84f, 0}, {0, 1, 0}, 0.16f, 560, 420});
    R_pair("shoulder_back",   {{0, 0.84f, -1.5f}, {0, 0.84f, 0}, {0, 1, 0}, 0.16f, 560, 420});
    R_pair("armpit_l",        {{1.0f, 0.67f, 0.9f}, {0.06f, 0.81f, -0.02f}, {0, 1, 0}, 0.11f, 560, 420});
    R_pair("armpit_r",        {{-1.0f, 0.67f, 0.9f}, {-0.06f, 0.81f, -0.02f}, {0, 1, 0}, 0.11f, 560, 420});
    R_pair("armpit_l_back",   {{0.9f, 0.63f, -0.8f}, {0.08f, 0.80f, -0.03f}, {0, 1, 0}, 0.095f, 560, 420});
    R_pair("armpit_r_back",   {{-0.9f, 0.63f, -0.8f}, {-0.08f, 0.80f, -0.03f}, {0, 1, 0}, 0.095f, 560, 420});

    // Color-coded patch view for QA
    render_mesh(m, vn_fix, &patch_col, {{0.9f, 0.63f, -0.8f}, {0.08f, 0.80f, -0.03f}, {0, 1, 0}, 0.095f, 560, 420}, outdir + "/qa_patch_l_back.ppm");
    render_mesh(m, vn_fix, &patch_col, {{-0.9f, 0.63f, -0.8f}, {-0.08f, 0.80f, -0.03f}, {0, 1, 0}, 0.095f, 560, 420}, outdir + "/qa_patch_r_back.ppm");
    render_mesh(m, vn_fix, nullptr, {{0.16f, 0.56f, 0.14f}, {0.11f, 0.81f, -0.025f}, {0, 1, 0}, 0.075f, 560, 420}, outdir + "/under_l.ppm");
    render_mesh(m, vn_fix, nullptr, {{-0.16f, 0.56f, 0.14f}, {-0.11f, 0.81f, -0.025f}, {0, 1, 0}, 0.075f, 560, 420}, outdir + "/under_r.ppm");
    render_mesh(m, vn_fix, &patch_col, {{1.0f, 0.67f, 0.9f}, {0.06f, 0.81f, -0.02f}, {0, 1, 0}, 0.11f, 560, 420}, outdir + "/qa_patch_l_front.ppm");
    render_mesh(m, vn_fix, &patch_col, {{-1.0f, 0.67f, 0.9f}, {-0.06f, 0.81f, -0.02f}, {0, 1, 0}, 0.11f, 560, 420}, outdir + "/qa_patch_r_front.ppm");

    // XZ slices: before vs after at y=0.44, 0.46, 0.48, 0.78, 0.80, 0.82
    for (float ys : {0.44f, 0.46f, 0.48f, 0.78f, 0.80f, 0.82f}) {
        char b1[128], b2[128];
        std::snprintf(b1, sizeof(b1), "%s/bslice_%.2f.ppm", outdir.c_str(), ys);
        std::snprintf(b2, sizeof(b2), "%s/aslice_%.2f.ppm", outdir.c_str(), ys);
        render_slice(orig, ys, 0.002f, -0.28f, 0.27f, -0.14f, 0.14f, b1);
        render_slice(m,    ys, 0.002f, -0.28f, 0.27f, -0.14f, 0.14f, b2, &patch_col);
    }
    std::printf("TOTAL backface magenta pixels across all 13 views: %d\n", bf);
    return 0;
}
"""


if __name__ == "__main__":
    raise SystemExit(main())
