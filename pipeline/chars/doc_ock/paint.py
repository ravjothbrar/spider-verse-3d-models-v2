#!/usr/bin/env python3
"""AAA V2 PBR procedural texture synthesis & packaging for Doc Ock (doc_ock.glb).

Major V2 overhaul on the new watertight 85,000-tri bake (baked/doc_ock/):
- Exact 3D millimeter-locked sunglasses (double-bridge + tilted Z-separated lenses
  + 3D capsule temple arms — ZERO bleed onto eye sockets, brow, or cheeks!)
- Realistic Alfred Molina warm peach-tan skin with clean anatomical tonal shading,
  subtle glabella/forehead creases, sculpted nasolabial folds, light jaw stubble,
  natural dusty-rose parted lips, fine directional eyebrows — ZERO dark dirt smears!
- Rich layered dark espresso-umber hair with radial crown-part directional strand
  micro-height & feathered hairline (NOT waxy plastic!)
- Valid-masked tangent-space normal healing & gentle per-material smoothing
- Sharpened wool trench coat, espresso lining, buttons, leather vest, ribbed
  turtleneck, gleaming steel waist harness, gloves, boots, mirror-chrome bellows
  tentacles, and 4 fiery glowing orange claw optical cores (emissiveStrength 2.2).

Usage:
    python paint.py [--preview-seg]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import cKDTree

PIPELINE = Path("/home/antigravity/spider_pipeline")
sys.path.insert(0, str(PIPELINE / "lib"))

from paint_utils import (
    aa_mask,
    blend_layer,
    brushed_metal,
    cavity_mask,
    cloth_weave,
    curvature_from_normals,
    decode_normal_map,
    dilate_uv_map,
    encode_normal_map,
    fbm_3d,
    height_to_normal,
    hex_to_rgb,
    leather_grain,
    load_baked,
    rnm_combine,
    save_pbr_maps,
    sdf_circle_2d,
    sdf_ellipse_2d,
    sdf_segment_2d,
    smoothstep,
)

BAKED_DIR = PIPELINE / "baked" / "doc_ock"
OUT_DIR = PIPELINE / "chars" / "doc_ock"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Re-verified claw optical core hubs on the NEW watertight bake (baked/doc_ock/)
CLAW_CORES = [
    ("UL", np.array([-0.1264, 0.9115, 0.1517], np.float32), np.array([0.418, -0.030, 0.908], np.float32)),
    ("UR", np.array([0.2723, 0.7903, 0.0517], np.float32), np.array([-0.382, -0.137, 0.914], np.float32)),
    ("LL", np.array([-0.3266, 0.2630, 0.0823], np.float32), np.array([-0.007, 0.487, 0.874], np.float32)),
    ("LR", np.array([0.3610, 0.3034, 0.0513], np.float32), np.array([-0.326, 0.044, 0.945], np.float32)),
]

# Front trench coat buttons re-checked on the new watertight bake
COAT_BUTTONS = [
    (-0.044, 0.618),
    (-0.052, 0.568),
    (-0.058, 0.517),
    (-0.064, 0.464),
    (0.113, 0.616),
    (0.107, 0.568),
]


def _font(sz: int = 12) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _dist_to_polyline(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Minimum Euclidean distance from each 3D point to a polyline."""
    dmin = np.full(pts.shape[0], 1e9, dtype=np.float32)
    for i in range(len(poly) - 1):
        a = poly[i]
        b = poly[i + 1]
        ab = b - a
        denom = max(float(np.dot(ab, ab)), 1e-12)
        t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
        proj = a + t[:, None] * ab
        d = np.linalg.norm(pts - proj, axis=1)
        dmin = np.minimum(dmin, d)
    return dmin


def _dist_to_segment_3d(pos: np.ndarray, a: tuple[float, float, float], b: tuple[float, float, float]) -> np.ndarray:
    """Exact 3D distance from every texel in `pos` (H, W, 3) to segment a->b."""
    pa = np.asarray(a, dtype=np.float32)
    pb = np.asarray(b, dtype=np.float32)
    ab = pb - pa
    denom = max(float(np.dot(ab, ab)), 1e-12)
    rel = pos - pa
    t = np.clip((rel @ ab) / denom, 0.0, 1.0)
    proj = pa + t[..., None] * ab
    return np.linalg.norm(pos - proj, axis=-1).astype(np.float32)


def _rot_ellipse_sd(u: np.ndarray, v: np.ndarray, cu: float, cv: float, rx: float, ry: float, deg: float) -> np.ndarray:
    """Signed distance to a rotated 2D ellipse (negative inside)."""
    rad = np.deg2rad(deg)
    ca, sa = float(np.cos(rad)), float(np.sin(rad))
    du = u - float(cu)
    dv = v - float(cv)
    ru = ca * du + sa * dv
    rv = -sa * du + ca * dv
    return ((np.hypot(ru / rx, rv / ry) - 1.0) * min(rx, ry)).astype(np.float32)


def _valid_masked_smooth(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized convolution smoothing strictly inside `mask` (zero gutter bleed)."""
    if sigma <= 0.05:
        return arr
    m = mask.astype(np.float32)
    w = ndimage.gaussian_filter(m, sigma=sigma)
    if arr.ndim == 2:
        num = ndimage.gaussian_filter(arr * m, sigma=sigma)
        return np.where(w > 1e-4, num / np.maximum(w, 1e-4), arr).astype(np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[-1]):
        num = ndimage.gaussian_filter(arr[..., c] * m, sigma=sigma)
        out[..., c] = np.where(w > 1e-4, num / np.maximum(w, 1e-4), arr[..., c])
    return out


def heal_normals(n_high_rgb: np.ndarray, valid: np.ndarray, z_thresh: float = 0.35) -> np.ndarray:
    """Replace inverted/grazing bake ray-hit artifacts inside `valid` with nearest clean normal."""
    n = decode_normal_map(n_high_rgb)
    good = valid & (n[..., 2] >= z_thresh)
    bad = valid & (~good)
    n_healed = n.copy()
    if bad.any() and good.any():
        _, idx = ndimage.distance_transform_edt(~good, return_indices=True)
        nearest_n = n[idx[0], idx[1]]
        # Blend bad pixels softly toward valid neighbor (or flat if neighbor also weak)
        n_healed[bad] = nearest_n[bad]
    # Re-normalize strictly
    ln = np.maximum(np.linalg.norm(n_healed, axis=-1, keepdims=True), 1e-6)
    n_healed = n_healed / ln
    print(f"[nrm] Healed {int(bad.sum())} inverted/grazing texels (z < {z_thresh:.2f})")
    return encode_normal_map(n_healed)


def _hair_flow_direction(pos: np.ndarray) -> np.ndarray:
    """3D unit tangent flow of Alfred Molina's center-parted wavy bowl cut."""
    x = pos[..., 0]
    y = pos[..., 1]
    z = pos[..., 2]
    # Part sits near (x=0.068, y=0.880, z=0.175); hair sweeps outward in X & downward (-Y) & slightly back (-Z)
    dx = x - 0.068
    sign_x = np.tanh(dx / 0.012)
    # Front bangs sweep outward and down toward temples; sides flare slightly outward over ears
    tx = sign_x * (0.72 + 0.25 * smoothstep(0.16, 0.22, z))
    ty = -0.82 - 0.28 * smoothstep(0.84, 0.79, y)
    tz = -0.35 * smoothstep(0.20, 0.11, z) + 0.18 * smoothstep(0.86, 0.89, y)
    ln = np.maximum(np.sqrt(tx * tx + ty * ty + tz * tz), 1e-5)
    return np.stack([tx / ln, ty / ln, tz / ln], axis=-1).astype(np.float32)


def build_tentacle_mask(pos: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact 4-tentacle + 4-claw mask directly from the NEW baked/doc_ock/lowpoly_uv.glb."""
    cache_path = OUT_DIR / "tentacle_mask.npy"
    pts_valid = pos[valid]

    m = trimesh.load(BAKED_DIR / "lowpoly_uv.glb", force="mesh")
    v = np.asarray(m.vertices, dtype=np.float32)
    f = np.asarray(m.faces, dtype=np.int32)
    q = np.round(v * 20000.0).astype(np.int64)
    _, uniq_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    uv = v[uniq_idx]
    uf = inv[f]

    e0 = uf[:, [0, 1]]
    e1 = uf[:, [1, 2]]
    e2 = uf[:, [2, 0]]
    edges = np.vstack([e0, e1, e2])
    elen = np.linalg.norm(uv[edges[:, 0]] - uv[edges[:, 1]], axis=1).astype(np.float32)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    ws = np.concatenate([elen, elen])
    adj = coo_matrix((ws, (rows, cols)), shape=(len(uv), len(uv))).tocsr()

    # Exact connected components: isolate UR component (second largest: 12,136 tris!)
    n_comp, comp_lbl = csgraph.connected_components(adj, directed=False)
    sizes = np.bincount(comp_lbl)
    ur_id = int(np.argsort(-sizes)[1])
    v_is_tent = comp_lbl == ur_id

    poly_ul = np.array([
        [0.015, 0.565, -0.088],
        [-0.020, 0.585, -0.068],
        [-0.068, 0.618, -0.048],
        [-0.120, 0.662, -0.020],
        [-0.162, 0.708, 0.008],
        [-0.192, 0.758, 0.032],
        [-0.206, 0.812, 0.052],
        [-0.202, 0.862, 0.078],
        [-0.175, 0.908, 0.106],
        [-0.142, 0.916, 0.138],
        [-0.126, 0.912, 0.152],
    ], dtype=np.float32)

    poly_ll = np.array([
        [0.010, 0.555, -0.095],
        [-0.028, 0.510, -0.118],
        [-0.068, 0.460, -0.170],
        [-0.115, 0.405, -0.220],
        [-0.165, 0.348, -0.258],
        [-0.215, 0.290, -0.278],
        [-0.260, 0.232, -0.268],
        [-0.298, 0.194, -0.210],
        [-0.320, 0.188, -0.125],
        [-0.335, 0.205, -0.035],
        [-0.334, 0.236, 0.035],
        [-0.327, 0.263, 0.082],
    ], dtype=np.float32)

    poly_lr = np.array([
        [0.028, 0.560, -0.095],
        [0.048, 0.518, -0.128],
        [0.072, 0.465, -0.205],
        [0.105, 0.408, -0.265],
        [0.150, 0.352, -0.300],
        [0.205, 0.298, -0.308],
        [0.260, 0.252, -0.282],
        [0.312, 0.228, -0.215],
        [0.352, 0.232, -0.125],
        [0.368, 0.252, -0.035],
        [0.366, 0.282, 0.022],
        [0.361, 0.303, 0.051],
    ], dtype=np.float32)

    d_ul = _dist_to_polyline(uv, poly_ul)
    d_ll = _dist_to_polyline(uv, poly_ll)
    d_lr = _dist_to_polyline(uv, poly_lr)

    c_ul = np.linalg.norm(uv - CLAW_CORES[0][1], axis=1)
    c_ll = np.linalg.norm(uv - CLAW_CORES[2][1], axis=1)
    c_lr = np.linalg.norm(uv - CLAW_CORES[3][1], axis=1)

    v_tube_ul = (d_ul < 0.050) | ((c_ul < 0.148) & (uv[:, 0] < -0.01) & (uv[:, 1] > 0.72))
    v_tube_ll = (d_ll < 0.058) | ((c_ll < 0.158) & (uv[:, 0] < -0.20) & (uv[:, 1] < 0.45))
    v_tube_lr = (d_lr < 0.058) | ((c_lr < 0.158) & (uv[:, 0] > 0.19) & (uv[:, 1] < 0.49))

    coat_back_z = np.interp(
        uv[:, 1],
        [0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70, 0.74],
        [-0.088, -0.072, -0.050, -0.022, 0.004, 0.020, 0.028, 0.036],
    )
    in_front_of_back = uv[:, 2] > coat_back_z
    coat_protect_ul = (uv[:, 0] > -0.145) & (uv[:, 1] < 0.76) & in_front_of_back & (uv[:, 2] > -0.005)
    coat_protect_ll = (uv[:, 0] > -0.170) & (uv[:, 1] > 0.34) & in_front_of_back
    coat_protect_lr = (uv[:, 0] < 0.140) & (uv[:, 1] > 0.36) & in_front_of_back
    coat_protect_back_hem = (np.abs(uv[:, 0] - 0.01) < 0.12) & (uv[:, 1] < 0.34) & (uv[:, 2] > -0.18)

    v_cand = (
        v_is_tent
        | (v_tube_ul & ~coat_protect_ul)
        | (v_tube_ll & ~coat_protect_ll & ~coat_protect_back_hem)
        | (v_tube_lr & ~coat_protect_lr & ~coat_protect_back_hem)
    )

    back_hub = (
        (uv[:, 0] > -0.070) & (uv[:, 0] < 0.085)
        & (uv[:, 1] > 0.495) & (uv[:, 1] < 0.618)
        & (uv[:, 2] <= coat_back_z - 0.004)
    )
    v_cand |= back_hub

    ef = uf[v_cand[uf[:, 0]] & v_cand[uf[:, 1]] & v_cand[uf[:, 2]]]
    rc = np.concatenate([ef[:, 0], ef[:, 1], ef[:, 2]])
    cc = np.concatenate([ef[:, 1], ef[:, 2], ef[:, 0]])
    sub_adj = coo_matrix((np.ones_like(rc, np.int8), (rc, cc)), shape=(len(uv), len(uv)))
    _, sub_lbl = csgraph.connected_components(sub_adj, directed=False)
    keep_lbls = set()
    for _, c_xyz, _ in CLAW_CORES:
        idx = int(np.argmin(np.linalg.norm(uv - c_xyz, axis=1)))
        keep_lbls.add(int(sub_lbl[idx]))
    v_tent_clean = np.isin(sub_lbl, list(keep_lbls))
    v_tent_clean |= v_is_tent

    print(f"[seg] Tentacle verts: {int(v_tent_clean.sum())} / {len(uv)} (comps={n_comp}, UR comp={int(v_is_tent.sum())})")

    tree = cKDTree(uv)
    _, nn_idx = tree.query(pts_valid, k=1, workers=-1)
    tent_valid = v_tent_clean[nn_idx]

    claw_d = np.full(pts_valid.shape[0], 1e9, dtype=np.float32)
    for _, c_xyz, _ in CLAW_CORES:
        claw_d = np.minimum(claw_d, np.linalg.norm(pts_valid - c_xyz, axis=1))
    claw_valid = tent_valid & (claw_d < 0.145)

    mask_full = np.zeros(valid.shape, dtype=bool)
    mask_full[valid] = tent_valid
    claw_full = np.zeros(valid.shape, dtype=bool)
    claw_full[valid] = claw_valid

    np.save(cache_path, mask_full)
    np.save(OUT_DIR / "claw_mask.npy", claw_full)
    return mask_full, claw_full


def build_masks(baked: dict) -> dict[str, np.ndarray]:
    """Build exact millimeter-locked V2 semantic masks directly from NEW baked/doc_ock/."""
    pos = baked["pos"]
    nrm = baked["normal_low"]
    ao = baked["ao"]
    rf = baked["relief_fine"]
    rm = baked["relief_med"]
    valid = baked["valid"]

    x = pos[..., 0]
    y = pos[..., 1]
    z = pos[..., 2]
    nx = nrm[..., 0]
    ny = nrm[..., 1]
    nz = nrm[..., 2]

    tentacle_mask, claw_mask = build_tentacle_mask(pos, valid)
    body = valid & (~tentacle_mask)

    # ------------------------------------------------------------------
    # 1. HEAD (skin + ears + hair + glasses) with smooth jaw & nape curves
    # ------------------------------------------------------------------
    # Exact parabolic sculpted jawline curve measured from 2.5mm Z-jump scan:
    dx_jaw = np.abs(x - 0.072)
    jaw_y_pts = np.array([0.000, 0.008, 0.016, 0.024, 0.032, 0.040], np.float32)
    jaw_y_vals = np.array([0.7405, 0.7412, 0.7445, 0.7545, 0.7640, 0.7740], np.float32)
    jaw_z_vals = np.array([0.2030, 0.2025, 0.1975, 0.1895, 0.1720, 0.1550], np.float32)
    jaw_y_lim = np.interp(dx_jaw, jaw_y_pts, jaw_y_vals).astype(np.float32)
    jaw_z_lim = np.interp(dx_jaw, jaw_y_pts, jaw_z_vals).astype(np.float32)

    # Smooth signed margin ABOVE/IN-FRONT-OF the sculpted jawline (positive = jaw/face skin, negative = throat/turtleneck)
    # Using smooth min-distance to avoid any sharp 90-degree corners or sawtooth steps!
    jaw_margin = np.minimum((y - jaw_y_lim) * 1.15, (z - jaw_z_lim) * 0.90)
    # Smooth feathered turtleneck-vs-jaw transition weight (crisp 1.4mm fitted collar edge!)
    tn_jaw_w = smoothstep(0.0008, -0.0006, jaw_margin) * (y < 0.776).astype(np.float32)

    neck_back_y = 0.776 - 0.12 * np.clip(z - 0.08, 0.0, 0.14)
    t_front = smoothstep(0.140, 0.170, z)
    head_y_lo = neck_back_y * (1.0 - t_front) + (jaw_y_lim - 0.005) * t_front
    head_dist_xz = np.hypot((x - 0.068) / 0.070, (z - 0.158) / 0.100)
    head_mask = body & (y >= head_y_lo) & (y <= 0.895) & (head_dist_xz < 1.16)
    head_mask &= ~((x < 0.022) & (y < 0.798))
    head_mask &= ~((x > 0.118) & (y < 0.780))
    head_mask |= body & (x > 0.008) & (x < 0.056) & (y > 0.804) & (y < 0.878) & (z > 0.110) & (z < 0.236)
    head_mask |= body & (x > 0.085) & (x < 0.132) & (y > 0.804) & (y < 0.878) & (z > 0.110) & (z < 0.236)
    head_mask |= body & (x > 0.006) & (x < 0.128) & (y > 0.788) & (y < 0.893) & (z > 0.055) & (z < 0.190) & (np.hypot((x - 0.066) / 0.062, (z - 0.128) / 0.074) < 1.10)
    jaw_band = body & (x >= 0.032) & (x <= 0.114) & (z >= 0.150) & (z <= 0.222) & (y >= jaw_y_lim - 0.006) & (y <= 0.788)
    head_mask |= jaw_band

    # ------------------------------------------------------------------
    # 2. FACE SKIN + EARS vs CRISP ORGANIC HAIRLINE (zero grey temple haze!)
    # ------------------------------------------------------------------
    bang_x_pts = np.array([0.030, 0.039, 0.046, 0.054, 0.062, 0.070, 0.078, 0.088, 0.098, 0.106, 0.116], np.float32)
    bang_y_pts = np.array([0.811, 0.816, 0.820, 0.822, 0.819, 0.822, 0.826, 0.827, 0.822, 0.817, 0.810], np.float32)
    bang_y = np.interp(x, bang_x_pts, bang_y_pts).astype(np.float32)
    strand_jit = 0.0014 * np.sin(x * 780.0 + z * 190.0) + 0.0009 * np.cos(x * 1350.0 + y * 220.0)
    bang_y_wavy = bang_y + strand_jit

    side_z_pts = np.array([0.740, 0.762, 0.778, 0.790, 0.802, 0.812, 0.820, 0.832], np.float32)
    side_z_vals = np.array([0.140, 0.144, 0.149, 0.155, 0.159, 0.165, 0.188, 0.212], np.float32)
    side_z_curve = np.interp(y, side_z_pts, side_z_vals).astype(np.float32) + 0.0008 * np.sin(y * 780.0 + x * 160.0)

    # Crisp 1.4mm hairline & 2.2mm nape (eliminates muddy 6mm grey transition!)
    hair_edge_y = smoothstep(bang_y_wavy - 0.0008, bang_y_wavy + 0.0006, y)
    hair_edge_z = smoothstep(side_z_curve + 0.0012, side_z_curve - 0.0010, z)
    hair_w = np.maximum(hair_edge_y, hair_edge_z)

    sb_l_d = sdf_ellipse_2d(z, y, 0.183, 0.811, 0.0064, 0.0104)
    sb_r_d = sdf_ellipse_2d(z, y, 0.181, 0.810, 0.0064, 0.0104)
    sb_l_w = aa_mask(sb_l_d + strand_jit * 0.4, width=0.0012) * ((x < 0.044) & (y > 0.798)).astype(np.float32)
    sb_r_w = aa_mask(sb_r_d + strand_jit * 0.4, width=0.0012) * ((x > 0.100) & (y > 0.797)).astype(np.float32)
    hair_w = np.maximum(hair_w, np.maximum(sb_l_w, sb_r_w) * 0.94)

    # Full ears cleanly exposed warm skin (including lower rear earlobe)
    ear_keep_l = aa_mask(sdf_ellipse_2d(z, y, 0.169, 0.798, 0.0110, 0.0138), width=0.0014) * (x < 0.049)
    ear_keep_r = aa_mask(sdf_ellipse_2d(z, y, 0.168, 0.798, 0.0108, 0.0136), width=0.0014) * (x > 0.095)
    hair_w = hair_w * (1.0 - 0.96 * np.maximum(ear_keep_l, ear_keep_r))

    hair_w = np.where((y > 0.831) | (x < 0.029) | (x > 0.116), 1.0, hair_w)
    hair_w = np.where(z < 0.138, 1.0, hair_w)
    hair_w = np.where((y < 0.768) & (z < 0.150), 0.0, hair_w)
    hair_w = np.where(head_mask, np.clip(hair_w, 0.0, 1.0), 0.0).astype(np.float32)

    skin_mask = head_mask & (hair_w < 0.55)
    hair_mask = head_mask & (~skin_mask)

    # ------------------------------------------------------------------
    # 3. RAZOR-SHARP ROUND DOUBLE-BRIDGE SUNGLASSES
    # ------------------------------------------------------------------
    d_lens_l = _rot_ellipse_sd(x, y, 0.0532, 0.7960, 0.0115, 0.0087, +4.5)
    d_lens_r = _rot_ellipse_sd(x, y, 0.0914, 0.7953, 0.0121, 0.0088, -3.5)

    z_sep = 0.2178 + 0.17 * (y - 0.796)
    glasses_front_shell = head_mask & (z > z_sep) & (x > 0.036) & (x < 0.110) & (y > 0.782) & (y < 0.809)

    lens_sd = np.minimum(d_lens_l, d_lens_r)
    # Catch all front & slightly tilted lower-edge glass texels (kills last 9 edge skin px!)
    lens_front_ok = glasses_front_shell & (nz > -0.05) & (z > z_sep + 0.0005)
    glasses_lens_w = aa_mask(lens_sd + 0.0001, width=0.00032) * lens_front_ok.astype(np.float32)

    rim_outer_w = (
        aa_mask(lens_sd - 0.0023, width=0.00038)
        * smoothstep(-0.0005, 0.00005, lens_sd)
        * glasses_front_shell.astype(np.float32)
    )
    lens_back_w = aa_mask(lens_sd - 0.0022, width=0.00040) * (glasses_front_shell & (nz < -0.05)).astype(np.float32)

    # Double bridge between inner rims (lower arched bridge + upper straight brow bar)
    br_guard = head_mask & (x > 0.061) & (x < 0.083) & (y > 0.798) & (y < 0.805) & (z > 0.2246)
    br_lo = np.minimum(
        sdf_segment_2d(x, y, 0.0642, 0.7998, 0.0722, 0.8010),
        sdf_segment_2d(x, y, 0.0722, 0.8010, 0.0798, 0.7996),
    ) - 0.00088
    br_hi = sdf_segment_2d(x, y, 0.0618, 0.8031, 0.0825, 0.8027) - 0.00080
    bridge_w = aa_mask(np.minimum(br_lo, br_hi), width=0.00038) * br_guard.astype(np.float32)

    d_arm_l = _dist_to_segment_3d(pos, (0.0402, 0.7975, 0.2280), (0.0365, 0.8135, 0.1975))
    d_arm_r = _dist_to_segment_3d(pos, (0.1048, 0.7965, 0.2255), (0.1088, 0.8135, 0.1945))
    arm_l_ok = head_mask & (x < 0.0442) & (z > 0.196) & (z < 0.232) & (y > 0.792) & (y < 0.818)
    arm_r_ok = head_mask & (x > 0.1003) & (z > 0.193) & (z < 0.230) & (y > 0.791) & (y < 0.818)
    arms_w = np.maximum(
        aa_mask(d_arm_l - 0.0024, width=0.00045) * arm_l_ok.astype(np.float32),
        aa_mask(d_arm_r - 0.0024, width=0.00045) * arm_r_ok.astype(np.float32),
    )

    glasses_frame_w = np.maximum.reduce([rim_outer_w, lens_back_w, bridge_w, arms_w])
    # Strictly suppress frame over front pure lens glass!
    glasses_frame_w *= (1.0 - glasses_lens_w)
    glasses_any_w = np.clip(glasses_lens_w + glasses_frame_w, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 4. OPEN FRONT TORSO INTERIOR: TURTLENECK, WAIST HARNESS, INNER LEATHER VEST
    # ------------------------------------------------------------------
    front_torso = body & (~head_mask) & (z > 0.085) & (nz > -0.25)

    harness_left = 0.014 - 0.010 * (y - 0.54)
    harness_right = 0.115 - 0.018 * (0.58 - y)
    harness_mask = (
        front_torso
        & (y >= 0.500) & (y <= 0.585)
        & (x >= harness_left) & (x <= harness_right)
        & (z < 0.188) & (z > 0.095)
    )
    harness_mask &= ~((x > 0.095) & (y < 0.520) & (nx > 0.35))

    tn_left = 0.024 + 0.024 * smoothstep(0.75, 0.58, y)
    tn_right = 0.100 + 0.008 * smoothstep(0.72, 0.58, y)
    turtleneck_mask = (
        body & (~head_mask) & (~harness_mask)
        & (y >= 0.584) & (y <= 0.772)
        & (x >= tn_left) & (x <= tn_right)
        & (z > 0.110) & (nz > -0.35)
    )
    turtleneck_mask |= body & (~head_mask) & (y >= 0.720) & (y <= 0.768) & (x > 0.032) & (x < 0.112) & (z > 0.140)
    # Also ensure smooth jaw->turtleneck feather applies cleanly across neck collar
    tn_jaw_w = np.where(head_mask & (y < 0.776) & (z < 0.218), np.clip(tn_jaw_w, 0.0, 1.0), 0.0).astype(np.float32)

    vest_left_strip = (x >= tn_left - 0.015) & (x < tn_left + 0.002) & (y >= 0.582) & (y <= 0.722)
    vest_right_strip = (x > tn_right - 0.002) & (x <= tn_right + 0.016) & (y >= 0.578) & (y <= 0.718)
    vest_mask = (
        front_torso & (~head_mask) & (~harness_mask) & (~turtleneck_mask)
        & (vest_left_strip | vest_right_strip) & (z > 0.115) & (nz > -0.15)
    )

    # ------------------------------------------------------------------
    # 5. GLOVES & BOOTS
    # ------------------------------------------------------------------
    glove_l_mask = (
        body & (x < -0.152) & (x > -0.240)
        & (y >= 0.422) & (y <= 0.480)
        & (z > 0.110) & (z < 0.220)
    )
    glove_r_mask = (
        body & (x > 0.168) & (x < 0.255)
        & (y >= 0.455) & (y <= 0.506)
        & (z > -0.050) & (z < 0.125)
    )
    glove_mask = glove_l_mask | glove_r_mask

    boot_l_mask = body & (y <= 0.070) & (x < -0.05) & (x > -0.24) & (z > -0.24) & (z < 0.29)
    boot_r_mask = body & (y <= 0.068) & (x > 0.03) & (x < 0.23) & (z > -0.24) & (z < 0.13)
    boot_mask = boot_l_mask | boot_r_mask
    boot_sole_mask = boot_mask & (y <= 0.017)

    # ------------------------------------------------------------------
    # 6. TROUSERS vs TRENCH COAT
    # ------------------------------------------------------------------
    trouser_left_edge = np.interp(y, [0.06, 0.18, 0.26, 0.34, 0.42, 0.50], [-0.185, -0.162, -0.138, -0.105, -0.068, -0.004])
    trouser_right_edge = np.interp(y, [0.06, 0.18, 0.26, 0.34, 0.42, 0.50], [0.165, 0.162, 0.162, 0.156, 0.145, 0.114])
    pts_all = pos.reshape(-1, 3)
    leg_l_poly = np.array([
        [-0.140, 0.065, 0.140],
        [-0.118, 0.180, 0.168],
        [-0.088, 0.285, 0.205],
        [-0.055, 0.380, 0.168],
        [-0.020, 0.465, 0.125],
    ], np.float32)
    leg_r_poly = np.array([
        [0.112, 0.065, -0.025],
        [0.112, 0.180, 0.045],
        [0.112, 0.285, 0.115],
        [0.098, 0.380, 0.128],
        [0.065, 0.465, 0.115],
    ], np.float32)
    d_leg_l = _dist_to_polyline(pts_all, leg_l_poly).reshape(valid.shape)
    d_leg_r = _dist_to_polyline(pts_all, leg_r_poly).reshape(valid.shape)

    leg_rad = 0.068 + 0.018 * smoothstep(0.065, 0.42, y)
    in_leg_cyl = (d_leg_l < leg_rad) | (d_leg_r < leg_rad)
    in_pelvis = (y >= 0.365) & (y <= 0.502) & (x >= trouser_left_edge) & (x <= trouser_right_edge) & (z > 0.035)
    trouser_mask = (
        body & (~head_mask) & (~harness_mask) & (~turtleneck_mask) & (~vest_mask) & (~glove_mask) & (~boot_mask)
        & (y >= 0.065) & (y <= 0.502)
        & (in_leg_cyl | in_pelvis)
        & (z > -0.105)
    )
    trouser_mask &= ~((x < trouser_left_edge) & (y > 0.18) & (z > 0.06))
    trouser_mask &= ~((x > trouser_right_edge) & (y > 0.20) & (z > -0.03))
    trouser_mask |= (
        body & (~boot_mask) & (~glove_mask)
        & (y >= 0.065) & (y < 0.200)
        & ((d_leg_l < 0.066) | (d_leg_r < 0.066))
        & (z > -0.115)
    )

    coat_mask = (
        body
        & (~head_mask)
        & (~turtleneck_mask)
        & (~harness_mask)
        & (~vest_mask)
        & (~glove_mask)
        & (~boot_mask)
        & (~trouser_mask)
    )

    vec_to_axis_x = 0.01 - x
    vec_to_axis_z = 0.02 - z
    norm_xz = np.maximum(np.hypot(vec_to_axis_x, vec_to_axis_z), 1e-4)
    inward_dot = (nx * vec_to_axis_x + nz * vec_to_axis_z) / norm_xz
    coat_inner_lining = (
        coat_mask & (y < 0.46) & (inward_dot > 0.42) & (ao < 0.62)
        & (z < 0.14) & (z > -0.19) & (np.abs(x - 0.01) < 0.19)
    )
    coat_inner_lining &= ~((nz < -0.35) & (z < -0.12))

    btn_sd = np.full(valid.shape, 1e9, dtype=np.float32)
    for bx, by in COAT_BUTTONS:
        btn_sd = np.minimum(btn_sd, sdf_circle_2d(x, y, bx, by, 0.0072))
    coat_button_w = (
        aa_mask(btn_sd, width=0.0010)
        * (coat_mask & (z > 0.105) & (nz > 0.30)).astype(np.float32)
        * smoothstep(-0.00001, 0.00005, rf + 0.5 * rm)
    )

    return {
        "valid": valid,
        "tentacle": tentacle_mask,
        "claw": claw_mask,
        "head": head_mask,
        "skin": skin_mask,
        "hair": hair_mask,
        "hair_w": hair_w,
        "tn_jaw_w": tn_jaw_w,
        "glasses_lens": glasses_lens_w,
        "glasses_frame": glasses_frame_w,
        "glasses_any": glasses_any_w,
        "turtleneck": turtleneck_mask,
        "harness": harness_mask,
        "vest": vest_mask,
        "glove": glove_mask,
        "boot": boot_mask,
        "boot_sole": boot_sole_mask,
        "trouser": trouser_mask,
        "coat": coat_mask,
        "coat_inner": coat_inner_lining,
        "coat_button": coat_button_w,
    }


def _compute_face_features(pos: np.ndarray) -> dict[str, np.ndarray]:
    """Exact millimeter-locked face features (brows, lips, mouth line, nostrils, nasolabial, creases)."""
    x = pos[..., 0]
    y = pos[..., 1]
    z = pos[..., 2]

    # Dense subtle hair-stroke texture (zero pale-peach holes or notches!)
    brow_tex = 0.94 + 0.06 * np.sin((x - 0.072) * 2800.0 + (y - 0.810) * 1500.0)

    # Full symmetrical stern Alfred Molina eyebrows cleanly ABOVE upper glasses bar
    brow_l_sd = np.minimum(
        sdf_segment_2d(x, y, 0.0422, 0.8102, 0.0540, 0.8128),
        sdf_segment_2d(x, y, 0.0540, 0.8128, 0.0660, 0.8088),
    ) - 0.00265
    brow_r_sd = np.minimum(
        sdf_segment_2d(x, y, 0.0764, 0.8088, 0.0884, 0.8128),
        sdf_segment_2d(x, y, 0.0884, 0.8128, 0.1004, 0.8100),
    ) - 0.00265
    brow_zone = (z > 0.210) & (y > 0.805) & (y < 0.819) & (x > 0.039) & (x < 0.104)
    brows_w = aa_mask(np.minimum(brow_l_sd, brow_r_sd), width=0.00085) * brow_zone.astype(np.float32) * brow_tex

    # Lips matching sculpted mouth crease: center=(0.0725, 0.7646), corners=(0.058, 0.7652) .. (0.087, 0.7650)
    lip_zone = (z > 0.206) & (y > 0.757) & (y < 0.773) & (x > 0.053) & (x < 0.092)
    upper_lip = aa_mask(sdf_ellipse_2d(x, y, 0.0725, 0.7664, 0.0138, 0.0033), width=0.0010)
    bow_dip = np.exp(-((x - 0.0725) / 0.0028) ** 2) * smoothstep(0.7670, 0.7694, y)
    upper_lip = np.clip(upper_lip * (1.0 - 0.55 * bow_dip), 0.0, 1.0)
    lower_lip = aa_mask(sdf_ellipse_2d(x, y, 0.0725, 0.7625, 0.0122, 0.0031), width=0.0010)
    lips_w = np.clip(np.maximum(upper_lip * 0.92, lower_lip), 0.0, 1.0) * lip_zone.astype(np.float32)

    # Crisp thin mouth parting line + subtle stern downward corner accents
    mouth_sd = np.minimum(
        sdf_segment_2d(x, y, 0.0586, 0.7650, 0.0725, 0.7646),
        sdf_segment_2d(x, y, 0.0725, 0.7646, 0.0860, 0.7648),
    ) - 0.00064
    mouth_line_w = aa_mask(mouth_sd, width=0.00040) * lip_zone.astype(np.float32)
    corner_l = np.exp(-(((x - 0.0582) / 0.0021) ** 2 + ((y - 0.7644) / 0.0019) ** 2))
    corner_r = np.exp(-(((x - 0.0866) / 0.0021) ** 2 + ((y - 0.7643) / 0.0019) ** 2))

    # Subtle nostril ovals strictly tucked under sculpted nose tip
    nostril_l = np.exp(-(((x - 0.0680) / 0.0023) ** 2 + ((y - 0.7752) / 0.0014) ** 2))
    nostril_r = np.exp(-(((x - 0.0774) / 0.0023) ** 2 + ((y - 0.7750) / 0.0014) ** 2))
    nostrils_w = np.clip(np.maximum(nostril_l, nostril_r), 0.0, 1.0) * (z > 0.218).astype(np.float32)

    # Soft nose underside shadow & wing creases
    nose_under = np.exp(-(((x - 0.0725) / 0.0086) ** 2 + ((y - 0.7736) / 0.0027) ** 2)) * (z > 0.216).astype(np.float32)
    wing_l = aa_mask(sdf_segment_2d(x, y, 0.0628, 0.7795, 0.0642, 0.7745) - 0.0013, width=0.0015)
    wing_r = aa_mask(sdf_segment_2d(x, y, 0.0822, 0.7793, 0.0808, 0.7743) - 0.0013, width=0.0015)
    nose_wings = np.maximum(wing_l, wing_r) * (z > 0.215).astype(np.float32)

    # Sculpted nasolabial folds framing cheeks/mouth
    nl_l = np.minimum(
        sdf_segment_2d(x, y, 0.0620, 0.7768, 0.0552, 0.7684),
        sdf_segment_2d(x, y, 0.0552, 0.7684, 0.0526, 0.7594),
    )
    nl_r = np.minimum(
        sdf_segment_2d(x, y, 0.0828, 0.7765, 0.0894, 0.7681),
        sdf_segment_2d(x, y, 0.0894, 0.7681, 0.0918, 0.7591),
    )
    nasolabial = smoothstep(0.0033, 0.0003, np.minimum(nl_l, nl_r)) * (z > 0.205).astype(np.float32)

    ch_l = np.exp(-(((x - 0.047) / 0.0075) ** 2 + ((y - 0.770) / 0.0110) ** 2))
    ch_r = np.exp(-(((x - 0.097) / 0.0075) ** 2 + ((y - 0.769) / 0.0110) ** 2))
    cheek_hollow = np.clip(ch_l + ch_r, 0.0, 1.0) * (z > 0.194).astype(np.float32)

    chin_crease = np.exp(-(((x - 0.0725) / 0.0102) ** 2 + ((y - 0.7578) / 0.0020) ** 2)) * (z > 0.206).astype(np.float32)

    glabella = np.exp(-(((x - 0.0720) / 0.0018) ** 2 + ((y - 0.8102) / 0.0046) ** 2)) * (z > 0.220).astype(np.float32)
    f_line1 = np.exp(-(((y - 0.8155) / 0.0011) ** 2 + ((x - 0.0720) / 0.0155) ** 2)) * (z > 0.219).astype(np.float32)
    f_line2 = np.exp(-(((y - 0.8195) / 0.0011) ** 2 + ((x - 0.0725) / 0.0138) ** 2)) * (z > 0.218).astype(np.float32)

    return {
        "brows": brows_w.astype(np.float32),
        "lips": lips_w.astype(np.float32),
        "mouth_line": np.clip(mouth_line_w + 0.62 * np.maximum(corner_l, corner_r), 0.0, 1.0).astype(np.float32),
        "nostrils": nostrils_w.astype(np.float32),
        "nose_under": nose_under.astype(np.float32),
        "nose_wings": nose_wings.astype(np.float32),
        "nasolabial": nasolabial.astype(np.float32),
        "cheek_hollow": cheek_hollow.astype(np.float32),
        "chin_crease": chin_crease.astype(np.float32),
        "forehead_creases": np.clip(glabella * 0.95 + f_line1 * 0.55 + f_line2 * 0.42, 0.0, 1.0).astype(np.float32),
    }


def render_seg_preview(baked: dict, masks: dict, out_path: Path) -> None:
    """Render full-body + ULTRA-CLOSE-UP head/glasses/lips/brows segmentation verification sheet."""
    m = baked["valid"]
    pts = baked["pos"][m]
    nrm = baked["normal_low"][m]
    feats = _compute_face_features(baked["pos"])

    col = np.full((*m.shape, 3), (0.35, 0.40, 0.32), dtype=np.float32)
    col[masks["coat_inner"]] = (0.55, 0.25, 0.12)
    col[masks["trouser"]] = (0.42, 0.42, 0.48)
    col[masks["boot"]] = (0.62, 0.36, 0.16)
    col[masks["boot_sole"]] = (0.20, 0.12, 0.08)
    col[masks["glove"]] = (0.85, 0.50, 0.18)
    col[masks["vest"]] = (0.70, 0.35, 0.20)
    col[masks["turtleneck"]] = (0.14, 0.16, 0.24)
    col[masks["harness"]] = (0.85, 0.92, 1.00)
    col[masks["hair"]] = (0.42, 0.26, 0.16)
    col[masks["skin"]] = (0.94, 0.74, 0.60)
    col = blend_layer(col, (0.20, 0.85, 0.30), feats["brows"] * masks["skin"])        # brows: green
    col = blend_layer(col, (0.85, 0.28, 0.32), feats["lips"] * masks["skin"])         # lips: rose-red
    col = blend_layer(col, (0.20, 0.05, 0.05), feats["mouth_line"] * masks["skin"])   # mouth line: dark
    col = blend_layer(col, (0.15, 0.10, 0.10), feats["nostrils"] * masks["skin"])     # nostrils: dark
    col = blend_layer(col, (0.05, 0.92, 1.00), masks["glasses_frame"])                # frame: cyan
    col = blend_layer(col, (0.06, 0.18, 0.98), masks["glasses_lens"])                 # lens: vivid blue
    col[masks["tentacle"]] = (0.72, 0.76, 0.84)
    col[masks["claw"]] = (0.48, 0.30, 0.88)
    col = blend_layer(col, (1.0, 0.85, 0.0), masks["coat_button"])

    for _, c_xyz, c_n in CLAW_CORES:
        rel = baked["pos"] - c_xyz
        ax = np.abs(rel @ c_n)
        rad = np.linalg.norm(rel - (rel @ c_n)[..., None] * c_n, axis=-1)
        cm = (ax < 0.015) & (rad < 0.012) & ((baked["normal_low"] @ c_n) > 0.25)
        col[cm] = (1.0, 0.2, 0.0)

    c_val = col[m]

    def _proj_basis(center, right, up, fwd, span_u, span_v, size=(480, 500), title="", sr=2):
        W, H = size
        right = right / np.linalg.norm(right)
        up = up / np.linalg.norm(up)
        fwd = fwd / np.linalg.norm(fwd)
        rel = pts - center
        u = rel @ right
        v = rel @ up
        d = rel @ fwd
        hu, hv = span_u * 0.5, span_v * 0.5
        keep = (u >= -hu) & (u <= hu) & (v >= -hv) & (v <= hv)
        u, v, d, n, c = u[keep], v[keep], d[keep], nrm[keep], c_val[keep]
        order = np.argsort(d)
        u, v, n, c = u[order], v[order], n[order], c[order]
        px = np.clip(((u + hu) / span_u * (W - 1)).astype(np.int32), 0, W - 1)
        py = np.clip(((hv - v) / span_v * (H - 1)).astype(np.int32), 0, H - 1)
        nd = 0.45 + 0.55 * np.clip(n @ fwd, 0.0, 1.0)
        rgb = (np.clip(c * nd[:, None], 0, 1) * 255).astype(np.uint8)
        arr = np.full((H, W, 3), (20, 24, 32), dtype=np.uint8)
        for dy in range(-sr, sr + 1):
            for dx in range(-sr, sr + 1):
                if dx * dx + dy * dy <= sr * sr + 1:
                    arr[np.clip(py + dy, 0, H - 1), np.clip(px + dx, 0, W - 1)] = rgb
        img = Image.fromarray(arr)
        drw = ImageDraw.Draw(img)
        drw.rectangle([0, 0, W, 22], fill=(10, 12, 16))
        drw.text((6, 4), title, fill=(240, 244, 250), font=_font(12))
        return img

    X = np.array([1, 0, 0], np.float32)
    Y = np.array([0, 1, 0], np.float32)
    Z = np.array([0, 0, 1], np.float32)
    fwd_34r = np.array([0.55, -0.05, 0.835], np.float32); fwd_34r /= np.linalg.norm(fwd_34r)
    r_34r = np.cross(fwd_34r, Y); r_34r /= np.linalg.norm(r_34r)
    u_34r = np.cross(r_34r, fwd_34r)
    fwd_34l = np.array([-0.55, -0.05, 0.835], np.float32); fwd_34l /= np.linalg.norm(fwd_34l)
    r_34l = np.cross(fwd_34l, Y); r_34l /= np.linalg.norm(r_34l)
    u_34l = np.cross(r_34l, fwd_34l)

    hc = np.array([0.070, 0.798, 0.195], np.float32)
    p_f = _proj_basis(np.array([0, 0.50, 0], np.float32), X, Y, Z, 0.92, 1.02, (460, 500), "FRONT (+Z)", sr=1)
    p_b = _proj_basis(np.array([0, 0.50, 0], np.float32), -X, Y, -Z, 0.92, 1.02, (460, 500), "BACK (-Z)", sr=1)
    p_t = _proj_basis(np.array([0.02, 0.60, 0.12], np.float32), X, Y, Z, 0.34, 0.36, (460, 500), "TORSO / HARNESS / BTN", sr=2)
    p_bt = _proj_basis(np.array([0.0, 0.17, 0.05], np.float32), X, Y, Z, 0.50, 0.37, (460, 500), "BOOTS / TROUSERS", sr=2)

    p_hf = _proj_basis(hc, X, Y, Z, 0.125, 0.135, (460, 500), "HEAD FRONT (brows=G lips=R frame=C lens=B)", sr=2)
    p_h34r = _proj_basis(hc, r_34r, u_34r, fwd_34r, 0.135, 0.145, (460, 500), "HEAD 3/4 RIGHT (zero socket bleed?)", sr=2)
    p_h34l = _proj_basis(hc, r_34l, u_34l, fwd_34l, 0.135, 0.145, (460, 500), "HEAD 3/4 LEFT (zero socket bleed?)", sr=2)
    p_hs = _proj_basis(np.array([0.068, 0.805, 0.165], np.float32), -Z, Y, X, 0.165, 0.155, (460, 500), "HEAD RIGHT (+X) SIDE (ear/arm/hair)", sr=2)

    sheet = Image.new("RGB", (460 * 4 + 30, 500 * 2 + 18), (12, 14, 18))
    sheet.paste(p_f, (6, 6)); sheet.paste(p_b, (472, 6)); sheet.paste(p_t, (938, 6)); sheet.paste(p_bt, (1404, 6))
    sheet.paste(p_hf, (6, 512)); sheet.paste(p_h34r, (472, 512)); sheet.paste(p_h34l, (938, 512)); sheet.paste(p_hs, (1404, 512))
    sheet.save(out_path)
    print(f"[seg] Saved preview: {out_path}")


def synthesize_pbr(baked: dict, masks: dict) -> dict[str, np.ndarray]:
    """Synthesize full 2048x2048 V2 AAA PBR maps with smooth normals & photorealistic face/hair."""
    pos = baked["pos"]
    nrm = baked["normal_low"]
    ao = baked["ao"]
    rf = baked["relief_fine"]
    rm = baked["relief_med"]
    rc = baked["relief_coarse"]
    valid = baked["valid"]
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]

    print("[pbr] Healing & valid-mask smoothing tangent-space normals...")
    n_high = heal_normals(baked["normal_high"], valid, z_thresh=0.35)
    n_high_vec = decode_normal_map(n_high)
    # Material-adaptive valid-masked tangent smoothing (strips scan grit while keeping crisp edges!)
    n_smooth_soft = encode_normal_map(_valid_masked_smooth(n_high_vec, valid, sigma=1.1))
    n_smooth_med = encode_normal_map(_valid_masked_smooth(n_high_vec, valid, sigma=0.75))
    n_smooth_crisp = encode_normal_map(_valid_masked_smooth(n_high_vec, valid, sigma=0.35))

    print("[pbr] Computing relief/curvature and 3D procedural micro-textures...")
    raised_f, recess_f = cavity_mask(rf, rm, rc, gain=15000.0)
    raised_hi, recess_hi = cavity_mask(rf, rm, None, gain=24000.0)
    curv = curvature_from_normals(n_smooth_med, valid, radius=2)
    curv_pos = np.clip(curv, 0.0, 1.0)
    curv_neg = np.clip(-curv, 0.0, 1.0)

    n_low = fbm_3d(pos, freq=7.0, octaves=3, seed=11, valid_mask=valid)
    n_mid = fbm_3d(pos, freq=28.0, octaves=3, seed=29, valid_mask=valid)
    n_hi = fbm_3d(pos, freq=120.0, octaves=2, seed=47, valid_mask=valid)
    n_pore = fbm_3d(pos, freq=360.0, octaves=2, seed=73, valid_mask=valid)

    # Smooth micro-textures evaluated strictly in 3D world space (zero UV seams!)
    w_h, w_n = cloth_weave(pos, nrm, freq=185.0, warp_ratio=0.52, strength=0.36, valid_mask=valid)
    tw_h, tw_n = cloth_weave(pos, nrm, freq=230.0, warp_ratio=0.72, strength=0.32, valid_mask=valid)
    l_h, l_n = leather_grain(pos, nrm, freq=125.0, seed=7, strength=0.40, valid_mask=valid)
    br_h, br_n = brushed_metal(pos, nrm, freq=250.0, stretch=18.0, axis=(1.0, 0.0, 0.0), seed=3, strength=0.42, valid_mask=valid)
    br_diag_h, br_diag_n = brushed_metal(pos, nrm, freq=220.0, stretch=16.0, axis=(0.7, 0.7, 0.0), seed=9, strength=0.38, valid_mask=valid)

    # Ribbed turtleneck vertical knit
    knit_rib = 0.5 + 0.5 * np.sin(x * 840.0 + z * 165.0)
    knit_loop = 0.5 + 0.5 * np.sin(y * 1750.0)
    knit_h = (0.74 * knit_rib + 0.26 * knit_loop).astype(np.float32)
    knit_n = height_to_normal(knit_h, valid_mask=valid, strength=0.55)

    # Directional layered hair strand height (cross-flow perpendicular to radial crown part!)
    hflow = _hair_flow_direction(pos)
    # Construct cross-strand coordinate perpendicular to flow direction using radial angle around crown
    dx_h = x - 0.068
    dz_h = z - 0.172
    az_h = np.arctan2(dx_h, dz_h)
    r_h = np.hypot(dx_h, dz_h)
    # Blend cylindrical curl coordinates with front-to-back waves so ZERO seams occur at the top!
    warp = 0.012 * np.sin(y * 110.0 + z * 85.0) + 0.008 * (n_mid - 0.5)
    coord_cross = (az_h * 0.075 + warp)
    strand_macro = 0.5 + 0.5 * np.sin(coord_cross * 340.0 + (n_low - 0.5) * 4.5)
    strand_med = 0.5 + 0.5 * np.sin(coord_cross * 760.0 + np.sin(y * 130.0) * 1.4 + (n_mid - 0.5) * 2.5)
    strand_fine = 0.5 + 0.5 * np.sin(coord_cross * 1550.0 + y * 95.0 + (n_hi - 0.5) * 2.0)
    hair_h = (0.38 * strand_macro + 0.36 * strand_med + 0.26 * strand_fine).astype(np.float32)
    # Also gently modulate along hair flow to simulate silky strand breaks
    hair_shimmer = 0.5 + 0.5 * np.sin(r_h * 140.0 - y * 95.0 + (n_low - 0.5) * 3.0)
    hair_n = height_to_normal(hair_h, valid_mask=valid, strength=0.38)

    # Subtle realistic dermal pore micro-normal (fine & clean — ZERO gravelly skin!)
    skin_n = height_to_normal(n_pore, valid_mask=valid, strength=0.09)

    albedo = np.zeros((*valid.shape, 3), dtype=np.float32)
    rough = np.full(valid.shape, 0.85, dtype=np.float32)
    metal = np.zeros(valid.shape, dtype=np.float32)
    emissive = np.zeros((*valid.shape, 3), dtype=np.float32)
    n_final = n_smooth_med.copy()

    # ------------------------------------------------------------------
    # 1. TRENCH COAT (deep olive-charcoal woven wool + crisp seams)
    # ------------------------------------------------------------------
    coat = masks["coat"]
    c_base = hex_to_rgb("#1A1E18")
    c_dark = hex_to_rgb("#0F120E")
    c_worn = hex_to_rgb("#2F342B")
    c_alb = c_base + (n_low[..., None] - 0.5) * 0.032 + (w_h[..., None] - 0.5) * 0.016
    edge_coat = np.clip(0.60 * raised_f + 0.50 * curv_pos, 0.0, 1.0)
    c_alb = blend_layer(c_alb, c_worn, edge_coat * 0.56)
    c_alb = blend_layer(c_alb, c_dark, np.clip(recess_f * 0.55 + curv_neg * 0.30, 0.0, 1.0) * 0.50)
    hem_dark = smoothstep(0.28, 0.09, y)
    c_alb *= (1.0 - 0.14 * hem_dark[..., None])
    albedo[coat] = c_alb[coat]
    rough[coat] = np.clip(0.84 + (n_mid[coat] - 0.5) * 0.08 - edge_coat[coat] * 0.06, 0.72, 0.93)
    metal[coat] = 0.0
    n_coat = rnm_combine(n_smooth_soft, w_n, strength=0.30)
    n_final[coat] = n_coat[coat]

    # Inner espresso-brown coat lining
    ci = masks["coat_inner"]
    ci_alb = hex_to_rgb("#352217") + (n_low[..., None] - 0.5) * 0.04 + (w_h[..., None] - 0.5) * 0.016
    ci_alb = blend_layer(ci_alb, hex_to_rgb("#4E3324"), raised_f * 0.45)
    albedo[ci] = ci_alb[ci]
    rough[ci] = 0.74
    metal[ci] = 0.0

    # Coat buttons
    cb_w = masks["coat_button"]
    if np.any(cb_w > 0.01):
        btn_col = blend_layer(
            np.broadcast_to(hex_to_rgb("#191715"), albedo.shape),
            hex_to_rgb("#5A5652"),
            raised_hi * 0.70 + curv_pos * 0.50,
        )
        albedo = blend_layer(albedo, btn_col, cb_w)
        rough = rough * (1.0 - cb_w) + 0.24 * cb_w
        metal = metal * (1.0 - cb_w) + 0.52 * cb_w

    # ------------------------------------------------------------------
    # 2. TROUSERS (smooth charcoal-brown heavy cotton twill)
    # ------------------------------------------------------------------
    tr = masks["trouser"]
    tr_alb = hex_to_rgb("#1B1714") + (n_low[..., None] - 0.5) * 0.030 + (tw_h[..., None] - 0.5) * 0.016
    tr_alb = blend_layer(tr_alb, hex_to_rgb("#2E2823"), np.clip(raised_f * 0.55 + curv_pos * 0.40, 0.0, 1.0) * 0.52)
    tr_alb = blend_layer(tr_alb, hex_to_rgb("#100E0C"), recess_f * 0.45)
    knee_wear = np.exp(-((y - 0.25) / 0.07) ** 2) * np.clip(nrm[..., 2], 0.0, 1.0)
    tr_alb = blend_layer(tr_alb, hex_to_rgb("#352E28"), knee_wear * 0.28)
    albedo[tr] = tr_alb[tr]
    rough[tr] = np.clip(0.83 + (n_mid[tr] - 0.5) * 0.07 - knee_wear[tr] * 0.08, 0.70, 0.91)
    metal[tr] = 0.0
    n_tw = rnm_combine(n_smooth_soft, tw_n, strength=0.28)
    n_final[tr] = n_tw[tr]

    # ------------------------------------------------------------------
    # 3. INNER LEATHER JACKET / VEST
    # ------------------------------------------------------------------
    vst = masks["vest"]
    v_edge = np.clip(0.60 * raised_hi + 0.55 * curv_pos, 0.0, 1.0)
    v_alb = hex_to_rgb("#3B261A") + (n_mid[..., None] - 0.5) * 0.045
    v_alb = blend_layer(v_alb, hex_to_rgb("#5D3E2C"), v_edge * 0.60)
    v_alb = blend_layer(v_alb, hex_to_rgb("#22150E"), recess_f * 0.50)
    albedo[vst] = v_alb[vst]
    rough[vst] = np.clip(0.42 + (n_hi[vst] - 0.5) * 0.10 - v_edge[vst] * 0.08, 0.30, 0.54)
    metal[vst] = 0.0
    n_lea = rnm_combine(n_smooth_med, l_n, strength=0.35)
    n_final[vst] = n_lea[vst]

    # ------------------------------------------------------------------
    # 4. TURTLENECK (deep matte charcoal-black ribbed knit)
    # ------------------------------------------------------------------
    tn = masks["turtleneck"]
    tn_alb = blend_layer(np.broadcast_to(hex_to_rgb("#090A0C"), albedo.shape), hex_to_rgb("#16181C"), knit_rib * 0.62)
    tn_alb = blend_layer(tn_alb, hex_to_rgb("#202329"), raised_f * 0.28)
    tn_alb *= (0.78 + 0.22 * ao[..., None])
    albedo[tn] = tn_alb[tn]
    rough[tn] = 0.89
    metal[tn] = 0.0
    n_knit = rnm_combine(n_smooth_soft, knit_n, strength=0.45)
    n_final[tn] = n_knit[tn]

    # ------------------------------------------------------------------
    # 5. WAIST HARNESS (gleaming brushed silver-steel rings)
    # ------------------------------------------------------------------
    har = masks["harness"]
    h_raise = np.clip(0.70 * raised_hi + 0.45 * raised_f + 0.45 * curv_pos, 0.0, 1.0)
    h_groov = np.clip(0.75 * recess_hi + 0.50 * recess_f + 0.40 * curv_neg + (1.0 - ao) * 0.45, 0.0, 1.0)
    h_alb = blend_layer(np.broadcast_to(hex_to_rgb("#747C86"), albedo.shape), hex_to_rgb("#DCE4EC"), h_raise * 0.88)
    h_alb = blend_layer(h_alb, hex_to_rgb("#15181C"), np.clip(h_groov - 0.16, 0.0, 1.0) * 0.90)
    h_alb += (br_h[..., None] - 0.5) * 0.06
    albedo[har] = h_alb[har]
    rough[har] = np.clip(0.19 + h_groov[har] * 0.17 - h_raise[har] * 0.06 + (br_h[har] - 0.5) * 0.06, 0.12, 0.40)
    metal[har] = np.clip(0.95 - h_groov[har] * 0.12, 0.82, 0.97)
    n_har = rnm_combine(n_smooth_crisp, br_n, strength=0.38)
    n_final[har] = n_har[har]

    # ------------------------------------------------------------------
    # 6. GLOVES & LACE-UP BOOTS (rich espresso leather)
    # ------------------------------------------------------------------
    glb = masks["glove"]
    bt = masks["boot"]
    sole = masks["boot_sole"]
    lea_all = glb | (bt & ~sole)
    l_edge = np.clip(0.68 * raised_hi + 0.60 * curv_pos, 0.0, 1.0)
    l_alb = hex_to_rgb("#301E14") + (n_mid[..., None] - 0.5) * 0.045
    l_alb = blend_layer(l_alb, hex_to_rgb("#583B29"), l_edge * 0.65)
    l_alb = blend_layer(l_alb, hex_to_rgb("#170E09"), np.clip(recess_f * 0.60 + curv_neg * 0.30, 0.0, 1.0) * 0.55)
    toe_scuff = smoothstep(0.055, 0.025, y) * np.clip(nrm[..., 2], 0.0, 1.0) * bt.astype(np.float32)
    l_alb = blend_layer(l_alb, hex_to_rgb("#62432F"), toe_scuff * 0.30)
    albedo[lea_all] = l_alb[lea_all]
    rough[lea_all] = np.clip(0.40 + (n_hi[lea_all] - 0.5) * 0.09 - l_edge[lea_all] * 0.08, 0.28, 0.54)
    metal[lea_all] = 0.0
    n_final[lea_all] = n_lea[lea_all]

    s_alb = hex_to_rgb("#120E0C") + (n_hi[..., None] - 0.5) * 0.015
    albedo[sole] = s_alb[sole]
    rough[sole] = 0.68
    metal[sole] = 0.0

    # ------------------------------------------------------------------
    # 7. HEAD SKIN + HAIR (blended smoothly across feathered hairline!)
    # ------------------------------------------------------------------
    hd = masks["head"]
    hr_w = masks["hair_w"]
    tn_jaw_w = masks["tn_jaw_w"]
    feats = _compute_face_features(pos)

    # --- Realistic Alfred Molina warm olive-tan skin (calibrated ~5% warmer/deeper for AgX!) ---
    sk_base = hex_to_rgb("#A67554")
    sk_hi = hex_to_rgb("#BD8F6E")
    sk_flush = hex_to_rgb("#9D5440")
    sk_shade = hex_to_rgb("#724933")     # clean warm anatomical shadow (ZERO black dirt!)
    sk_fold = hex_to_rgb("#623C28")      # soft warm crease tone
    sk_stub = hex_to_rgb("#6E584B")      # subtle realistic 5-o'clock jaw/chin stubble
    sk_lip = hex_to_rgb("#884B3E")       # rich muted rose-terracotta lips
    sk_lip_lo = hex_to_rgb("#9B5D4F")    # slightly brighter lower lip highlight
    sk_mouth = hex_to_rgb("#2C120E")     # crisp thin mouth parting line
    sk_brow = hex_to_rgb("#140D08")      # full dense dark espresso-brown eyebrows

    # Smooth organic skin base (subtle micro-variation, ZERO noisy speckling!)
    sk_alb = sk_base + (n_low[..., None] - 0.5) * 0.024 + (n_mid[..., None] - 0.5) * 0.014 + (n_pore[..., None] - 0.5) * 0.008

    # Subtle highlights on high facial planes (forehead, nose bridge/tip, cheekbones, chin apex)
    forehead_hi = np.exp(-(((x - 0.073) / 0.022) ** 2 + ((y - 0.818) / 0.008) ** 2)) * (z > 0.214)
    nose_bridge_hi = np.exp(-(((x - 0.073) / 0.0040) ** 2 + ((y - 0.788) / 0.011) ** 2)) * (z > 0.224)
    chin_hi = np.exp(-(((x - 0.0725) / 0.0085) ** 2 + ((y - 0.7535) / 0.0042) ** 2)) * (z > 0.208)
    cheek_hi_l = np.exp(-(((x - 0.050) / 0.011) ** 2 + ((y - 0.784) / 0.008) ** 2)) * (z > 0.204)
    cheek_hi_r = np.exp(-(((x - 0.095) / 0.011) ** 2 + ((y - 0.783) / 0.008) ** 2)) * (z > 0.200)
    skin_hi_w = np.clip(0.50 * forehead_hi + 0.62 * nose_bridge_hi + 0.40 * chin_hi + 0.42 * (cheek_hi_l + cheek_hi_r), 0.0, 1.0)
    sk_alb = blend_layer(sk_alb, sk_hi, skin_hi_w * 0.42)

    # Natural rosy warmth on nose tip/wings, cheeks, and ears
    nose_rosy = np.exp(-(((x - 0.0725) / 0.009) ** 2 + ((y - 0.779) / 0.006) ** 2)) * (z > 0.220)
    cheek_rosy = (
        np.exp(-(((x - 0.052) / 0.012) ** 2 + ((y - 0.780) / 0.010) ** 2))
        + np.exp(-(((x - 0.093) / 0.012) ** 2 + ((y - 0.779) / 0.010) ** 2))
    ) * (z > 0.200)
    ear_rosy = ((x < 0.046) | (x > 0.098)) & (z < 0.186) & (z > 0.158) & (y > 0.784) & (y < 0.814)
    rosy_w = np.clip(0.56 * nose_rosy + 0.36 * cheek_rosy + 0.38 * ear_rosy.astype(np.float32), 0.0, 1.0)
    sk_alb = blend_layer(sk_alb, sk_flush, rosy_w * 0.36)

    # Warm sculptural shading under jaw, cheekbones, nasolabial folds, nose, chin crease & forehead furrows
    jaw_under = smoothstep(0.757, 0.744, y) * smoothstep(0.214, 0.194, z)
    sk_alb = blend_layer(sk_alb, sk_shade, jaw_under * 0.34)
    sk_alb = blend_layer(sk_alb, sk_shade, feats["cheek_hollow"] * 0.26)
    sk_alb = blend_layer(sk_alb, sk_fold, feats["nasolabial"] * 0.42)
    sk_alb = blend_layer(sk_alb, sk_shade, feats["nose_wings"] * 0.34)
    sk_alb = blend_layer(sk_alb, sk_fold, feats["nose_under"] * 0.44)
    sk_alb = blend_layer(sk_alb, sk_fold, feats["chin_crease"] * 0.32)
    sk_alb = blend_layer(sk_alb, sk_fold, feats["forehead_creases"] * 0.36)
    sk_alb = blend_layer(sk_alb, hex_to_rgb("#351A14"), feats["nostrils"] * 0.84)

    philtrum_protect = np.exp(-(((x - 0.0725) / 0.012) ** 2 + ((y - 0.7705) / 0.0042) ** 2))
    stubble_w = (
        smoothstep(0.766, 0.756, y) * smoothstep(0.742, 0.748, y)
        * (0.65 + 0.35 * n_pore)
        * (1.0 - np.clip(feats["lips"] * 1.2 + philtrum_protect * 0.90, 0.0, 1.0))
    )
    sk_alb = blend_layer(sk_alb, sk_stub, stubble_w * 0.22)

    sk_alb = blend_layer(sk_alb, sk_lip, feats["lips"] * 0.86)
    lo_lip_hi = feats["lips"] * smoothstep(0.7648, 0.7615, y)
    sk_alb = blend_layer(sk_alb, sk_lip_lo, lo_lip_hi * 0.42)
    sk_alb = blend_layer(sk_alb, sk_mouth, feats["mouth_line"] * 0.92)

    # Full dense symmetrical espresso eyebrows (zero gaps/notches!)
    sk_alb = blend_layer(sk_alb, sk_brow, feats["brows"] * 0.98)

    bang_shadow = smoothstep(0.55, 0.0, hr_w) * smoothstep(0.0, 0.35, ndimage.gaussian_filter(hr_w, sigma=1.4))
    sk_alb = blend_layer(sk_alb, sk_shade, bang_shadow * 0.16)

    # Crisp subtle contact shadow right above turtleneck collar edge
    collar_sh = smoothstep(0.50, 0.0, tn_jaw_w) * smoothstep(0.0, 0.35, ndimage.gaussian_filter(tn_jaw_w, sigma=1.1))
    sk_alb = blend_layer(sk_alb, sk_fold, collar_sh * 0.28)

    sk_rough = np.clip(
        0.54 - 0.08 * skin_hi_w - 0.05 * nose_rosy - 0.12 * feats["lips"] + (n_pore - 0.5) * 0.06,
        0.38, 0.58,
    )
    sk_norm = rnm_combine(n_smooth_soft, skin_n, strength=0.20)

    # --- Rich deep chocolate-espresso layered hair (satin micro-depth matching Reference!) ---
    hr_root = hex_to_rgb("#0D0805")
    hr_mid = hex_to_rgb("#19110C")
    hr_warm = hex_to_rgb("#322319")
    hr_sheen = hex_to_rgb("#483629")

    # Stronger valley AO contrast + directional strand highlights
    hair_ao = 0.25 + 0.75 * ao
    hr_alb = blend_layer(np.broadcast_to(hr_root, albedo.shape), hr_mid, np.clip(0.22 + 0.78 * hair_h, 0.0, 1.0) * hair_ao)
    hr_alb = blend_layer(hr_alb, hr_warm, np.clip(0.52 * strand_macro + 0.38 * raised_hi, 0.0, 1.0) * 0.66 * hair_ao)
    hr_alb = blend_layer(hr_alb, hr_sheen, np.clip(strand_fine * hair_shimmer * curv_pos, 0.0, 1.0) * 0.44)
    hr_alb = blend_layer(hr_alb, hr_root, np.clip(recess_hi * 0.58 + (1.0 - strand_macro) * 0.40 + (1.0 - ao) * 0.42, 0.0, 1.0) * 0.58)
    # Healthy natural satin hair sheen (0.46-0.56, glossy on sunlit strand crests, softer in valleys)
    hr_rough = np.clip(0.54 - 0.08 * strand_fine * hair_shimmer + (1.0 - strand_macro) * 0.04, 0.46, 0.58)
    hr_norm = rnm_combine(n_smooth_med, hair_n, strength=0.72)

    hd_alb = blend_layer(sk_alb, hr_alb, hr_w)
    hd_rough = sk_rough * (1.0 - hr_w) + hr_rough * hr_w
    hd_norm = encode_normal_map(
        _valid_masked_smooth(
            decode_normal_map(sk_norm) * (1.0 - hr_w[..., None]) + decode_normal_map(hr_norm) * hr_w[..., None],
            valid,
            sigma=0.0,
        )
    )
    # Smoothly feather head skin -> matte-black ribbed turtleneck along the sculpted jawline parabola!
    hd_alb = blend_layer(hd_alb, tn_alb, tn_jaw_w)
    hd_rough = hd_rough * (1.0 - tn_jaw_w) + 0.89 * tn_jaw_w
    hd_norm = encode_normal_map(
        _valid_masked_smooth(
            decode_normal_map(hd_norm) * (1.0 - tn_jaw_w[..., None]) + decode_normal_map(n_knit) * tn_jaw_w[..., None],
            valid,
            sigma=0.0,
        )
    )
    albedo[hd] = hd_alb[hd]
    rough[hd] = hd_rough[hd]
    metal[hd] = 0.0
    n_final[hd] = hd_norm[hd]

    # ------------------------------------------------------------------
    # 8. RAZOR-SHARP ROUND DOUBLE-BRIDGE SUNGLASSES (COMPOSITED LAST ON HEAD!)
    # ------------------------------------------------------------------
    g_lens = masks["glasses_lens"]
    g_frame = masks["glasses_frame"]

    if np.any(g_lens > 0.01):
        tint = smoothstep(0.787, 0.804, y)
        lens_col = blend_layer(
            np.broadcast_to(hex_to_rgb("#070B10"), albedo.shape),
            hex_to_rgb("#111B26"),
            tint * 0.70,
        )
        albedo = blend_layer(albedo, lens_col, g_lens)
        rough = rough * (1.0 - g_lens) + 0.13 * g_lens
        metal = metal * (1.0 - g_lens) + 0.14 * g_lens
        glass_n = encode_normal_map(_valid_masked_smooth(decode_normal_map(n_smooth_soft), valid, sigma=2.5))
        n_final = blend_layer(n_final, glass_n, g_lens * 0.82)

    if np.any(g_frame > 0.01):
        # Cool dark gunmetal steel (eliminates warm beige AgX rim glow!)
        frm_col = blend_layer(
            np.broadcast_to(hex_to_rgb("#22262C"), albedo.shape),
            hex_to_rgb("#48505A"),
            np.clip(0.55 * raised_hi + 0.45 * curv_pos, 0.0, 1.0) * 0.65,
        )
        albedo = blend_layer(albedo, frm_col, g_frame)
        rough = rough * (1.0 - g_frame) + 0.28 * g_frame
        metal = metal * (1.0 - g_frame) + 0.82 * g_frame

    # ------------------------------------------------------------------
    # 9. 4 MECHANICAL TENTACLES (gleaming liquid-chrome bellows rings!)
    # ------------------------------------------------------------------
    tent = masks["tentacle"]
    clw = masks["claw"]
    arm_only = tent & (~clw)

    t_groove = np.clip(0.85 * recess_hi + 0.60 * recess_f + 0.50 * curv_neg + (1.0 - ao) * 0.60, 0.0, 1.0)
    t_crest = np.clip(0.82 * raised_hi + 0.60 * raised_f + 0.55 * curv_pos, 0.0, 1.0)

    t_alb = blend_layer(np.broadcast_to(hex_to_rgb("#545C68"), albedo.shape), hex_to_rgb("#D0DAE5"), smoothstep(0.14, 0.70, t_crest) * 0.94)
    t_alb = blend_layer(t_alb, hex_to_rgb("#13161B"), smoothstep(0.24, 0.78, t_groove) * 0.94)
    t_alb += (br_diag_h[..., None] - 0.5) * 0.05
    albedo[arm_only] = t_alb[arm_only]
    rough[arm_only] = np.clip(0.16 + t_groove[arm_only] * 0.20 - t_crest[arm_only] * 0.05 + (n_mid[arm_only] - 0.5) * 0.05, 0.11, 0.40)
    metal[arm_only] = np.clip(0.96 - t_groove[arm_only] * 0.10, 0.84, 0.98)
    n_arm = rnm_combine(n_smooth_crisp, br_diag_n, strength=0.30)
    n_final[arm_only] = n_arm[arm_only]

    # ------------------------------------------------------------------
    # 10. 4 MECHANICAL CLAWS (dark satin gunmetal + razor edge highlights!)
    # ------------------------------------------------------------------
    c_alb = blend_layer(np.broadcast_to(hex_to_rgb("#2E343E"), albedo.shape), hex_to_rgb("#B2BECD"), smoothstep(0.24, 0.80, t_crest) * 0.90)
    c_alb = blend_layer(c_alb, hex_to_rgb("#12151A"), smoothstep(0.28, 0.82, t_groove) * 0.88)
    c_alb += (br_diag_h[..., None] - 0.5) * 0.045
    albedo[clw] = c_alb[clw]
    rough[clw] = np.clip(0.22 + t_groove[clw] * 0.16 - t_crest[clw] * 0.07 + (n_mid[clw] - 0.5) * 0.05, 0.14, 0.42)
    metal[clw] = np.clip(0.93 - t_groove[clw] * 0.10, 0.80, 0.96)
    n_final[clw] = n_arm[clw]

    # ------------------------------------------------------------------
    # 11. 4 FIERY GLOWING ORANGE-RED OPTICAL CORES (emissiveStrength 2.2!)
    # ------------------------------------------------------------------
    for name, c_xyz, c_n in CLAW_CORES:
        rel = pos - c_xyz
        axial = rel @ c_n
        radial_vec = rel - axial[..., None] * c_n
        r_dist = np.linalg.norm(radial_vec, axis=-1)
        face_ok = ((nrm @ c_n) > 0.25) & (np.abs(axial) < 0.014) & tent
        if not np.any(face_ok):
            print(f"[warn] Claw core {name} matched 0 pixels!")
            continue
        collar_m = smoothstep(0.0132, 0.0110, r_dist) * smoothstep(0.0068, 0.0080, r_dist) * face_ok
        albedo = blend_layer(albedo, hex_to_rgb("#111317"), collar_m * 0.92)
        rough = rough * (1.0 - collar_m) + 0.28 * collar_m
        metal = metal * (1.0 - collar_m) + 0.90 * collar_m

        lens_m = smoothstep(0.0088, 0.0068, r_dist) * face_ok
        hot_mid = smoothstep(0.0062, 0.0032, r_dist) * face_ok
        hot_core = smoothstep(0.0034, 0.0010, r_dist) * face_ok

        core_alb = np.zeros_like(albedo)
        core_alb = blend_layer(core_alb, hex_to_rgb("#CC2004"), lens_m)
        core_alb = blend_layer(core_alb, hex_to_rgb("#FF5E08"), hot_mid)
        core_alb = blend_layer(core_alb, hex_to_rgb("#FFE47A"), hot_core)

        albedo = blend_layer(albedo, core_alb, lens_m)
        rough = rough * (1.0 - lens_m) + 0.05 * lens_m
        metal = metal * (1.0 - lens_m) + 0.0 * lens_m

        emissive = blend_layer(emissive, hex_to_rgb("#D82205"), lens_m * 0.96)
        emissive = blend_layer(emissive, hex_to_rgb("#FF660A"), hot_mid * 0.98)
        emissive = blend_layer(emissive, hex_to_rgb("#FFE888"), hot_core)
        print(f"[core] {name}: lens_px={int((lens_m > 0.2).sum())} hot_px={int((hot_core > 0.2).sum())}")

    # ------------------------------------------------------------------
    # 12. CRITICAL AO CLEANUP (prevents dark dirty smears on skin/hair/glasses!)
    # ------------------------------------------------------------------
    ao_adj = np.clip(ao, 0.0, 1.0).copy()
    deep_skirt = masks["coat_inner"] | (coat & (y < 0.43))
    ao_adj[deep_skirt] = np.maximum(ao_adj[deep_skirt], 0.28 + 0.72 * ao_adj[deep_skirt])
    # Strong smooth lift on face skin so crevices behind glasses/nose/mouth never turn dirty black!
    sk_lift = masks["skin"] & (hr_w < 0.5)
    ao_adj[sk_lift] = np.maximum(ao_adj[sk_lift], 0.72 + 0.28 * ao_adj[sk_lift])
    # Keep hair curls rich dark espresso with crisp wave valley depth
    ao_adj[masks["hair"]] = np.maximum(ao_adj[masks["hair"]], 0.34 + 0.66 * ao_adj[masks["hair"]])
    # Keep glasses frames crisp metallic & lenses crystal bright in reflection
    ao_adj[g_frame > 0.15] = np.maximum(ao_adj[g_frame > 0.15], 0.78)
    ao_adj[g_lens > 0.15] = 1.0

    return {
        "albedo": np.clip(albedo, 0.0, 1.0),
        "ao": ao_adj,
        "roughness": np.clip(rough, 0.02, 1.0),
        "metallic": np.clip(metal, 0.0, 1.0),
        "normal": n_final,
        "emissive": np.clip(emissive, 0.0, 1.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview-seg", action="store_true", help="Only render seg_preview.png and exit")
    args = ap.parse_args()

    print("[doc_ock] Loading baked buffers from NEW watertight bake...")
    baked = load_baked(BAKED_DIR)
    masks = build_masks(baked)

    for k, v in masks.items():
        if v.dtype == bool:
            print(f"  mask {k:14s}: {int(v.sum()):7d} px")
        elif k not in ("hair_w", "tn_jaw_w"):
            print(f"  mask {k:14s}: {int((v > 0.2).sum()):7d} px (>0.2)")

    render_seg_preview(baked, masks, OUT_DIR / "seg_preview.png")
    if args.preview_seg:
        return

    maps = synthesize_pbr(baked, masks)
    maps_dir = OUT_DIR / "maps"
    saved = save_pbr_maps(
        maps_dir,
        albedo_rgb=maps["albedo"],
        ao=maps["ao"],
        roughness=maps["roughness"],
        metallic=maps["metallic"],
        normal_rgb=maps["normal"],
        valid_mask=baked["valid"],
        emissive_rgb=maps["emissive"],
        dilate_px=16,
        ao_lift=0.25,
    )
    # Re-save emissive.png with tight 3px gutter dilation (zero WebGL mipmap bleed!)
    em_tight = dilate_uv_map(np.clip(maps["emissive"], 0.0, 1.0), baked["valid"], pixels=3, fill_value=(0.0, 0.0, 0.0))
    p_em = maps_dir / "emissive.png"
    Image.fromarray((np.clip(em_tight, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(p_em)
    saved["emissive"] = p_em
    print(f"[doc_ock] Saved PBR maps (emissive dilate=3px): { {k: str(v) for k, v in saved.items()} }")


if __name__ == "__main__":
    main()
