#!/usr/bin/env python3
"""Procedural 3D-space PBR painter for Spider-Gwen (Ghost-Spider) — V2 Ultra-Smooth & Sharp.

Matches /home/antigravity/upload/spider-gwen.png across all 360 degrees on the
Wave 1 watertight 85,000-tri bake with:
- Valid-masked baked normal healing (nrm_z < 0.35 eliminated) + silky smooth suit normals
- Solid uniform pearl-white hood/mask/shoulders/arms (zero dimples/lumpiness)
- Sleek subtle satin micro-hex charcoal-black torso & legs (zero Swiss-cheese holes)
- Catmull-Rom spline eye rims, chest sweetheart chevron, back arch, and hip wings
- Tight 2-3 px emissive dilation (zero WebGL mipmap halo)
- Razor-sharp cyan-webbed magenta hood lining, forearm sleeves, side halftone stripes,
  and clean matte-canvas teal/white high-top sneakers.

Usage:
    python paint.py [--preview-masks] [--fit-check]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

PIPELINE = Path("/home/antigravity/spider_pipeline")
sys.path.insert(0, str(PIPELINE / "lib"))

from paint_utils import (
    aa_mask,
    benday_halftone,
    blend_layer,
    cavity_mask,
    cloth_weave,
    decode_normal_map,
    dilate_uv_map,
    encode_normal_map,
    fbm_3d,
    hex_mesh,
    hex_to_rgb,
    load_baked,
    rnm_combine,
    save_pbr_maps,
    sdf_circle_2d,
    sdf_polygon_2d,
    sdf_segment_2d,
    smoothstep,
)

BAKED_DIR = PIPELINE / "baked/spider-gwen"
OUT_DIR = PIPELINE / "chars/spider-gwen"


# ---------------------------------------------------------------------------
# Smooth Catmull-Rom spline sampler for facet-free crisp contours
# ---------------------------------------------------------------------------
def sample_catmull_rom(
    ctrl_pts: list[tuple[float, float]],
    closed: bool = True,
    samples_per_seg: int = 8,
    alpha: float = 0.5,
) -> list[tuple[float, float]]:
    """Centripetal Catmull-Rom spline interpolation returning smooth dense polygon."""
    pts = np.asarray(ctrl_pts, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return [(float(p[0]), float(p[1])) for p in pts]

    def _tj(ti: float, pi: np.ndarray, pj: np.ndarray) -> float:
        d = float(np.linalg.norm(pj - pi))
        return ti + max(d, 1e-6) ** alpha

    out: list[tuple[float, float]] = []
    segs = n if closed else (n - 1)
    for i in range(segs):
        if closed:
            p0 = pts[(i - 1) % n]
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
        else:
            p1 = pts[i]
            p2 = pts[i + 1]
            p0 = pts[i - 1] if i > 0 else (2.0 * p1 - p2)
            p3 = pts[i + 2] if i + 2 < n else (2.0 * p2 - p1)

        t0 = 0.0
        t1 = _tj(t0, p0, p1)
        t2 = _tj(t1, p1, p2)
        t3 = _tj(t2, p2, p3)
        ts = np.linspace(t1, t2, samples_per_seg, endpoint=False)
        for t in ts:
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
            out.append((float(c[0]), float(c[1])))
    if not closed:
        out.append((float(pts[-1, 0]), float(pts[-1, 1])))
    return out


# ---------------------------------------------------------------------------
# Arm vs torso/thigh exact empty-air split curves (verified on Wave 1 mesh)
# ---------------------------------------------------------------------------
_ARM_Y_KNOTS = np.array(
    [0.48, 0.50, 0.52, 0.56, 0.60, 0.64, 0.68, 0.72, 0.76, 0.80, 0.83, 0.86, 0.89],
    dtype=np.float32,
)
_ARM_X_POS = np.array(
    [0.098, 0.100, 0.101, 0.103, 0.106, 0.102, 0.092, 0.082, 0.077, 0.0765, 0.0765, 0.0765, 0.078],
    dtype=np.float32,
)
_ARM_X_NEG = np.array(
    [-0.104, -0.105, -0.106, -0.113, -0.117, -0.111, -0.095, -0.080, -0.068, -0.065, -0.064, -0.068, -0.078],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Wave 1 sculpted mask control polygons (glTF X, Y) — spline-smoothed!
# ---------------------------------------------------------------------------
# Viewer's left eye (x < 0, character's right eye) snapped dead-on to Wave 1 green/yellow sculpted groove
EYE_L_CTRL = [
    (-0.0110, 1.0195),
    (-0.0168, 1.0148),
    (-0.0252, 1.0138),
    (-0.0332, 1.0172),
    (-0.0382, 1.0252),
    (-0.0408, 1.0362),
    (-0.0394, 1.0468),
    (-0.0345, 1.0520),
    (-0.0282, 1.0496),
    (-0.0215, 1.0410),
    (-0.0154, 1.0302),
]

# Viewer's right eye (x > 0, character's left eye) snapped dead-on to Wave 1 green/yellow sculpted groove
EYE_R_CTRL = [
    (0.0078, 1.0172),
    (0.0144, 1.0114),
    (0.0230, 1.0092),
    (0.0320, 1.0124),
    (0.0394, 1.0195),
    (0.0440, 1.0296),
    (0.0445, 1.0408),
    (0.0396, 1.0478),
    (0.0314, 1.0468),
    (0.0222, 1.0396),
    (0.0140, 1.0294),
]

EYE_L_OUTER_POLY = sample_catmull_rom(EYE_L_CTRL, closed=True, samples_per_seg=8)
EYE_R_OUTER_POLY = sample_catmull_rom(EYE_R_CTRL, closed=True, samples_per_seg=8)

# Chest white sweetheart yoke + shoulder horn curves locked to Wave 1 sculpted groove
# Sharp corner points kept explicit by splitting into crisp linear/spline segments.
def _build_chest_yoke_poly() -> list[tuple[float, float]]:
    left_horn_outer = sample_catmull_rom(
        [(-0.080, 0.858), (-0.075, 0.878), (-0.064, 0.896), (-0.049, 0.905), (-0.037, 0.909)],
        closed=False, samples_per_seg=6,
    )
    left_horn_inner = sample_catmull_rom(
        [(-0.037, 0.909), (-0.047, 0.895), (-0.058, 0.880)],
        closed=False, samples_per_seg=5,
    )
    left_v = sample_catmull_rom(
        [(-0.058, 0.880), (-0.032, 0.866), (-0.0055, 0.8525)],
        closed=False, samples_per_seg=5,
    )
    right_v = sample_catmull_rom(
        [(-0.0055, 0.8525), (0.020, 0.868), (0.0435, 0.8855)],
        closed=False, samples_per_seg=5,
    )
    right_horn_inner = sample_catmull_rom(
        [(0.0435, 0.8855), (0.0345, 0.8975), (0.0245, 0.909)],
        closed=False, samples_per_seg=5,
    )
    right_horn_outer = sample_catmull_rom(
        [(0.0245, 0.909), (0.042, 0.9035), (0.057, 0.894), (0.067, 0.879), (0.073, 0.858)],
        closed=False, samples_per_seg=6,
    )
    return (
        [(-0.145, 0.965), (-0.145, 0.856), (-0.081, 0.856)]
        + left_horn_outer
        + left_horn_inner[1:]
        + left_v[1:]
        + right_v[1:]
        + right_horn_inner[1:]
        + right_horn_outer[1:]
        + [(0.074, 0.856), (0.145, 0.856), (0.145, 0.965)]
    )


CHEST_WHITE_YOKE_POLY = _build_chest_yoke_poly()

# Curved side (Z, Y) hip-wing crescent arches locked pixel-for-pixel to hip_fit_diag.png!
HIP_WING_L_ZY = (
    sample_catmull_rom(
        [(0.066, 0.684), (0.056, 0.708), (0.042, 0.727), (0.024, 0.737), (0.005, 0.734), (-0.011, 0.719)],
        closed=False, samples_per_seg=6,
    )
    + sample_catmull_rom(
        [(-0.011, 0.719), (0.006, 0.730), (0.024, 0.731), (0.041, 0.720), (0.054, 0.702), (0.066, 0.684)],
        closed=False, samples_per_seg=6,
    )[1:]
)
HIP_WING_R_ZY = (
    sample_catmull_rom(
        [(0.067, 0.674), (0.057, 0.697), (0.043, 0.715), (0.026, 0.726), (0.006, 0.722), (-0.009, 0.706)],
        closed=False, samples_per_seg=6,
    )
    + sample_catmull_rom(
        [(-0.009, 0.706), (0.007, 0.718), (0.025, 0.720), (0.041, 0.709), (0.054, 0.692), (0.067, 0.674)],
        closed=False, samples_per_seg=6,
    )[1:]
)


# ---------------------------------------------------------------------------
# Valid-masked normal healing & smoothing (zero UV-gutter bleed, zero pits!)
# ---------------------------------------------------------------------------
def _masked_gaussian(arr: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized convolution Gaussian blur strictly respecting UV valid mask."""
    w = ndimage.gaussian_filter(valid.astype(np.float32), sigma=sigma, mode="nearest")
    safe_w = np.maximum(w, 1e-6)
    if arr.ndim == 2:
        num = ndimage.gaussian_filter(arr * valid, sigma=sigma, mode="nearest")
        return np.where(w > 1e-5, num / safe_w, 0.0).astype(np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[-1]):
        num = ndimage.gaussian_filter(arr[..., c] * valid, sigma=sigma, mode="nearest")
        out[..., c] = np.where(w > 1e-5, num / safe_w, 1.0 if c == 2 else 0.0)
    return out


def _renorm_tangent_normals(n_vec: np.ndarray, min_z: float = 0.0) -> np.ndarray:
    out = n_vec.astype(np.float32, copy=True)
    if min_z > 0.0:
        out[..., 2] = np.maximum(out[..., 2], min_z)
    length = np.linalg.norm(out, axis=-1, keepdims=True)
    flat = np.zeros_like(out)
    flat[..., 2] = 1.0
    return np.where(length > 1e-6, out / np.maximum(length, 1e-6), flat).astype(np.float32)


def heal_and_smooth_normals(
    n_high_rgb: np.ndarray, valid: np.ndarray, min_good_z: float = 0.35
) -> tuple[np.ndarray, np.ndarray, int]:
    """Heal negative/grazing baked normals (nrm_z < 0.35) & return (n_healed_vec, n_ultra_smooth_vec, n_healed)."""
    n_dec = decode_normal_map(n_high_rgb)
    finite = np.isfinite(n_dec).all(axis=-1)
    good = valid & finite & (n_dec[..., 2] >= min_good_z)
    bad = valid & (~good)
    n_bad = int(bad.sum())

    cur = np.where(good[..., None], n_dec, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    # Iterative masked neighbor fill expanding from good pixels into bad speckles/creases
    filled = good.copy()
    for sigma in (1.2, 2.5, 5.0):
        rem = valid & (~filled)
        if not rem.any():
            break
        blur_num = np.stack(
            [ndimage.gaussian_filter(cur[..., c] * filled, sigma=sigma, mode="nearest") for c in range(3)],
            axis=-1,
        )
        blur_w = ndimage.gaussian_filter(filled.astype(np.float32), sigma=sigma, mode="nearest")
        can_fill = rem & (blur_w > 1e-4)
        if can_fill.any():
            avg = blur_num[can_fill] / blur_w[can_fill, None]
            cur[can_fill] = _renorm_tangent_normals(avg, min_z=min_good_z)
            filled |= can_fill
    # Any remaining completely isolated tiny island gets flat tangent normal
    still = valid & (~filled)
    if still.any():
        cur[still] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    cur = _renorm_tangent_normals(cur, min_z=min_good_z)
    # Ultra-smooth base eliminates residual scan chatter/lumpy triangles across suit
    n_smooth = _masked_gaussian(cur, valid, sigma=1.8)
    n_smooth = _renorm_tangent_normals(n_smooth, min_z=0.55)
    return cur, n_smooth, n_bad


# ---------------------------------------------------------------------------
# Geometry-locked masks
# ---------------------------------------------------------------------------
def build_eye_masks(
    pos: np.ndarray, nrm: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (eye_rim, eye_lens, eye_rim_t) with smooth tapered SDF thickness."""
    H, W = valid.shape
    eye_rim = np.zeros((H, W), dtype=np.float32)
    eye_lens = np.zeros((H, W), dtype=np.float32)
    eye_rim_t = np.zeros((H, W), dtype=np.float32)

    roi = valid & (pos[..., 1] > 0.996) & (pos[..., 1] < 1.058) & (np.abs(pos[..., 0]) < 0.049) & (pos[..., 2] > 0.054)
    if not roi.any():
        return eye_rim, eye_lens, eye_rim_t

    x = pos[roi, 0]
    y = pos[roi, 1]
    nz = nrm[roi, 2]
    fwd = smoothstep(0.42, 0.62, nz)

    d_l = sdf_polygon_2d(x, y, EYE_L_OUTER_POLY)
    d_r = sdf_polygon_2d(x, y, EYE_R_OUTER_POLY)

    # Tapered expressive Spider-Gwen frame width: slightly bolder along upper-outer arch,
    # sleeker along bottom/inner corner (matches spider-gwen.png!).
    brow_bias = smoothstep(1.018, 1.046, y) * 0.55 + smoothstep(0.015, 0.038, np.abs(x)) * 0.45
    rim_w = 0.0024 + 0.0014 * brow_bias

    aa_w = 0.00048
    outer_l = aa_mask(d_l, aa_w)
    inner_l = aa_mask(d_l + rim_w, aa_w)
    outer_r = aa_mask(d_r, aa_w)
    inner_r = aa_mask(d_r + rim_w, aa_w)

    outer = np.maximum(outer_l, outer_r) * fwd
    inner = np.maximum(inner_l, inner_r) * fwd
    rim = np.clip(outer - inner, 0.0, 1.0)

    # Position across rim width (0=outer edge, 1=inner edge against lens) for subtle depth bevel
    d_min = np.minimum(d_l, d_r)
    rt = np.clip(-d_min / (rim_w + 1e-6), 0.0, 1.0)

    eye_rim[roi] = rim
    eye_lens[roi] = inner
    eye_rim_t[roi] = rt
    return eye_rim, eye_lens, eye_rim_t


def build_hood_masks(
    pos: np.ndarray, nrm: np.ndarray, ao: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (hood_int_mask, hood_web_mask, head_cavity_ao_zone) with ZERO mask/rim bleed."""
    H, W = valid.shape
    hood_int = np.zeros((H, W), dtype=np.float32)
    hood_web = np.zeros((H, W), dtype=np.float32)
    cav_zone = np.zeros((H, W), dtype=np.float32)

    roi = valid & (pos[..., 1] > 0.922) & (pos[..., 1] < 1.120) & (np.abs(pos[..., 0]) < 0.112)
    if not roi.any():
        return hood_int, hood_web, cav_zone

    p = pos[roi]
    n = nrm[roi]
    a = ao[roi]

    hc = np.array([-0.0020, 1.015, 0.032], dtype=np.float32)
    dp = p - hc
    r_xz = np.hypot(dp[:, 0], dp[:, 2])
    r_3d = np.linalg.norm(dp, axis=1) + 1e-6

    # Strict 3D ellipsoid protecting the entire pearl-white mask, cheeks, brow, chin & jaw
    me = (
        ((p[:, 0] + 0.001) / 0.050) ** 2
        + ((p[:, 1] - 1.016) / 0.058) ** 2
        + ((p[:, 2] - 0.064) / 0.056) ** 2
    )
    not_mask = smoothstep(0.96, 1.16, me)
    # Protect front neck column cleanly below chin
    neck_r = np.hypot(p[:, 0] + 0.001, p[:, 2] - 0.014)
    not_neck = np.where(p[:, 1] < 0.978, smoothstep(0.030, 0.041, neck_r), 1.0)
    # Protect far-front white hood outer rim / lip cleanly (zero pink spill onto outer rim!)
    not_front_rim = smoothstep(0.068, 0.044, p[:, 2])
    # Protect outer hood shell strictly: inward normal toward head center must be strongly positive
    inw_3d = -(dp * n).sum(axis=1) / r_3d
    inward_fac = smoothstep(0.22, 0.42, inw_3d)
    # Only inside the occluded hood cavity
    occ_fac = smoothstep(0.84, 0.60, a)
    # Keep strictly inside vertical interior span (above collar lip, below outer crown cap)
    y_fac = smoothstep(0.931, 0.941, p[:, 1]) * smoothstep(1.098, 1.084, p[:, 1])
    # Exclude top shoulder slope directly under hood bottom rim
    not_shoulder = smoothstep(0.42, 0.12, n[:, 1])

    hi = inward_fac * not_mask * not_neck * not_front_rim * occ_fac * y_fac * not_shoulder

    # Deep crown ceiling facing down inside top of hood
    top_inner = (
        smoothstep(1.055, 1.068, p[:, 1])
        * smoothstep(1.098, 1.084, p[:, 1])
        * smoothstep(-0.30, -0.62, n[:, 1])
        * occ_fac
        * not_mask
        * smoothstep(0.064, 0.038, p[:, 2])
    )
    hi = np.clip(np.maximum(hi, top_inner), 0.0, 1.0)
    # Harden transition slightly so the magenta lining meets the white inner lip crisply!
    hi = smoothstep(0.25, 0.72, hi)

    # Crisp scalloped cyan-aqua spiderweb in spherical hood coordinates
    theta = np.arctan2(dp[:, 0], -(dp[:, 2] + 1e-6))
    phi = np.arctan2(dp[:, 1], r_xz + 1e-6)

    n_spokes = 12.0
    spoke_u = (theta / (2.0 * np.pi)) * n_spokes
    spoke_frac = np.abs(np.mod(spoke_u, 1.0) - 0.5) * 2.0
    spoke_dist = (1.0 - spoke_frac) * (0.5 * 2.0 * np.pi / n_spokes)
    spokes = smoothstep(0.030, 0.013, spoke_dist)

    sag = 0.064 * (1.0 - spoke_frac) ** 1.35
    ring_coord = (phi + 0.85 + sag) * 4.7
    ring_frac = np.abs(np.mod(ring_coord, 1.0) - 0.5) * 2.0
    rings = smoothstep(0.125, 0.052, 1.0 - ring_frac)

    web = np.clip(np.maximum(spokes, rings), 0.0, 1.0) * hi

    cz = smoothstep(0.922, 0.945, p[:, 1]) * smoothstep(1.11, 1.08, p[:, 1]) * smoothstep(0.11, 0.065, r_xz)

    hood_int[roi] = hi
    hood_web[roi] = web
    cav_zone[roi] = cz
    return hood_int, hood_web, cav_zone


def build_arm_masks(
    pos: np.ndarray,
    nrm: np.ndarray,
    rf: np.ndarray,
    rm: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (arm_sleeve_mask, arm_web_mask, arm_region_mask) with crisp procedural webs."""
    H, W = valid.shape
    sleeve = np.zeros((H, W), dtype=np.float32)
    webs = np.zeros((H, W), dtype=np.float32)
    arm_reg = np.zeros((H, W), dtype=np.float32)

    roi = valid & (pos[..., 1] > 0.475) & (pos[..., 1] < 0.895) & (np.abs(pos[..., 0]) > 0.058)
    if not roi.any():
        return sleeve, webs, arm_reg

    p = pos[roi]
    n = nrm[roi]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    cut_pos = np.interp(y, _ARM_Y_KNOTS, _ARM_X_POS)
    cut_neg = np.interp(y, _ARM_Y_KNOTS, _ARM_X_NEG)
    is_l = (x > cut_pos).astype(np.float32)
    is_r = (x < cut_neg).astype(np.float32)
    in_arm = np.clip(is_l + is_r, 0.0, 1.0)
    # Guard front chest horn ONLY (armpit/inner bicep sits at |x|>0.072 or z<=0.038!)
    front_chest_guard = np.where((y > 0.80) & (np.abs(x) < 0.071) & (z > 0.038), 0.0, 1.0)
    in_arm = in_arm * front_chest_guard
    if in_arm.max() <= 0.0:
        return sleeve, webs, arm_reg

    # Local forearm V-cuff curves matching sculpted sleeve cuffs
    dx_l = x - 0.118; dz_l = z - 0.022
    dx_r = -(x - (-0.128)); dz_r = z - 0.018
    dx_a = np.where(x > 0, dx_l, dx_r)
    dz_a = np.where(x > 0, dz_l, dz_r)
    front_dip = np.clip((dz_a + 0.005) / 0.035, -1.0, 1.0)
    cuff_l = 0.728 - 0.021 * front_dip + 0.008 * np.clip(dx_a / 0.022, -1.0, 1.0)
    cuff_r = 0.722 - 0.026 * front_dip + 0.008 * np.clip(dx_a / 0.022, -1.0, 1.0)
    cuff_y = np.where(x > 0, cuff_l, cuff_r)

    # Razor-sharp anti-aliased cuff border (1.2mm transition)
    below_cuff = smoothstep(cuff_y + 0.0007, cuff_y - 0.0007, y)

    # Crisp pearl-white fingers / thumb / inner palm (tight crisp transitions, zero blurry fade!)
    sgn_x = np.where(x > 0, 1.0, -1.0)
    outward_nx = n[:, 0] * sgn_x
    is_palm = smoothstep(0.578, 0.571, y) * smoothstep(-0.02, -0.22, outward_nx)
    is_fingers = smoothstep(0.535, 0.530, y)
    is_thumb = smoothstep(0.571, 0.565, y) * smoothstep(0.023, 0.031, z) * smoothstep(0.24, -0.05, outward_nx)
    keep_sleeve = in_arm * below_cuff * (1.0 - np.clip(is_fingers + is_palm + is_thumb, 0.0, 1.0))

    # Pure razor-sharp procedural rounded scalloped cyan-aqua spiderweb around forearm cylinder!
    # (Eliminates offset double-vision relief chatter from old web_sculpt blend!)
    arm_y_pts = np.array([0.52, 0.56, 0.60, 0.64, 0.68, 0.72], dtype=np.float32)
    lx_c = np.interp(y, arm_y_pts, np.array([0.130, 0.129, 0.126, 0.124, 0.122, 0.118], dtype=np.float32))
    lz_c = np.interp(y, arm_y_pts, np.array([0.022, 0.022, 0.021, 0.020, 0.020, 0.020], dtype=np.float32))
    rx_c = np.interp(y, arm_y_pts, np.array([-0.138, -0.138, -0.135, -0.132, -0.129, -0.125], dtype=np.float32))
    rz_c = np.interp(y, arm_y_pts, np.array([0.018, 0.018, 0.018, 0.018, 0.018, 0.018], dtype=np.float32))
    ax = np.where(x > 0, x - lx_c, -(x - rx_c))
    az = np.where(x > 0, z - lz_c, z - rz_c)
    ang_a = np.arctan2(az, ax + 1e-6)

    n_spokes = 8.0
    spoke_u = (ang_a / (2.0 * np.pi)) * n_spokes
    spoke_d = np.abs(np.mod(spoke_u, 1.0) - 0.5) * 2.0  # 0 at cell center, 1 at spoke
    proc_spokes = smoothstep(0.87, 0.94, spoke_d)

    # Graceful rounded parabolic concave scallops dipping down between radial spokes!
    ring_y = (y - 0.531) / 0.024
    ring_sag = 0.22 * (1.0 - spoke_d * spoke_d)
    ring_d = np.abs(np.mod(ring_y + ring_sag, 1.0) - 0.5) * 2.0
    proc_rings = smoothstep(0.85, 0.93, ring_d)
    proc_web = np.maximum(proc_spokes, proc_rings) * keep_sleeve

    # Crisp uniform 1.5mm cyan edge trim right along cuff & bottom knuckle border
    cuff_trim = smoothstep(0.0017, 0.0006, np.abs(y - (cuff_y - 0.0012))) * keep_sleeve
    knuckle_trim = smoothstep(0.0016, 0.0006, np.abs(y - 0.534)) * keep_sleeve * smoothstep(-0.10, 0.16, outward_nx)

    web_final = np.clip(
        np.maximum.reduce([proc_web * 0.97, cuff_trim * 0.96, knuckle_trim * 0.88]),
        0.0,
        1.0,
    )

    sleeve[roi] = keep_sleeve
    webs[roi] = web_final
    arm_reg[roi] = in_arm
    return sleeve, webs, arm_reg


def build_torso_and_leg_masks(
    pos: np.ndarray,
    nrm: np.ndarray,
    valid: np.ndarray,
    arm_reg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (black_suit_mask, side_stripe_mask, stripe_dot_grad, collar_seam_line)."""
    H, W = valid.shape
    black = np.zeros((H, W), dtype=np.float32)
    stripe = np.zeros((H, W), dtype=np.float32)
    dot_grad = np.zeros((H, W), dtype=np.float32)
    seam_line = np.zeros((H, W), dtype=np.float32)

    # Smooth per-leg 3D centerlines verified on Wave 1 mesh
    ys_tbl = np.array(
        [0.08, 0.11, 0.14, 0.17, 0.20, 0.23, 0.26, 0.29, 0.32, 0.35, 0.38, 0.41, 0.44, 0.47, 0.50, 0.53, 0.56, 0.59, 0.62],
        dtype=np.float32,
    )
    f_cx = np.array(
        [0.025, 0.015, 0.009, 0.004, -0.002, -0.006, -0.009, -0.012, -0.015, -0.012, -0.018, -0.035, -0.042, -0.047, -0.051, -0.051, -0.044, -0.040, -0.048],
        dtype=np.float32,
    )
    f_cz = np.array(
        [0.022, 0.012, 0.009, 0.007, 0.006, 0.005, 0.003, 0.001, 0.002, 0.007, 0.020, 0.023, 0.024, 0.024, 0.024, 0.023, 0.020, 0.012, 0.008],
        dtype=np.float32,
    )
    b_cx = np.array(
        [-0.026, -0.029, -0.029, -0.028, -0.004, 0.004, 0.012, 0.019, 0.024, 0.027, 0.028, 0.032, 0.038, 0.041, 0.043, 0.044, 0.052, 0.058, 0.056],
        dtype=np.float32,
    )
    b_cz = np.array(
        [-0.238, -0.235, -0.232, -0.227, -0.186, -0.164, -0.141, -0.118, -0.095, -0.088, -0.049, 0.004, 0.011, 0.015, 0.017, 0.018, 0.019, 0.015, 0.010],
        dtype=np.float32,
    )

    roi = valid & (arm_reg < 0.5) & (pos[..., 1] > 0.055) & (pos[..., 1] < 0.945)
    if not roi.any():
        return black, stripe, dot_grad, seam_line

    p = pos[roi]
    n = nrm[roi]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    nx, ny, nz = n[:, 0], n[:, 1], n[:, 2]

    is_body = np.ones_like(y)

    # Front chest sweetheart yoke cutout — razor-sharp AA (0.00048m!)
    in_chest_roi = (y > 0.842) & (y < 0.945) & (z > -0.008) & (nz > -0.15)
    white_chest = np.zeros_like(y)
    chest_edge = np.zeros_like(y)
    if in_chest_roi.any():
        d_cw = sdf_polygon_2d(x[in_chest_roi], y[in_chest_roi], CHEST_WHITE_YOKE_POLY)
        fg = smoothstep(-0.15, 0.20, nz[in_chest_roi])
        white_chest[in_chest_roi] = aa_mask(d_cw, 0.00048) * fg
        # Razor-crisp subtle 0.7mm seam trace along white/black sweetheart border
        chest_edge[in_chest_roi] = smoothstep(0.0010, 0.0002, np.abs(d_cw)) * fg

    # Back arch yoke cutout locked to exact measured Wave 1 groove knots
    bk_x_knots = np.array([-0.072, -0.060, -0.048, -0.036, -0.024, -0.012, 0.000, 0.012, 0.024, 0.036, 0.048, 0.060, 0.072], dtype=np.float32)
    bk_y_knots = np.array([0.866, 0.876, 0.888, 0.896, 0.906, 0.915, 0.919, 0.919, 0.913, 0.906, 0.900, 0.892, 0.882], dtype=np.float32)
    arch_y = np.interp(x, bk_x_knots, bk_y_knots)
    in_back_roi = (y > 0.845) & (nz < 0.14)
    white_back = np.zeros_like(y)
    back_edge = np.zeros_like(y)
    if in_back_roi.any():
        db_y = y[in_back_roi] - arch_y[in_back_roi]
        bg = smoothstep(0.14, -0.06, nz[in_back_roi])
        white_back[in_back_roi] = smoothstep(-0.00050, 0.00050, db_y) * bg
        back_edge[in_back_roi] = smoothstep(0.0010, 0.0002, np.abs(db_y)) * bg

    # White upper shoulders / deltoid caps wrapping cleanly down over armpit crease
    white_shld = smoothstep(0.068, 0.074, np.abs(x)) * smoothstep(0.846, 0.858, y)
    white_neck = smoothstep(0.916, 0.921, y)

    # Subtle razor-clean hood collar V-seam directly under chin on white collar
    collar_v_y = 0.913 + 0.44 * np.abs(x + 0.0055)
    collar_v = (
        smoothstep(0.0013, 0.0003, np.abs(y - collar_v_y))
        * smoothstep(0.060, 0.048, np.abs(x + 0.0055))
        * smoothstep(-0.01, 0.25, nz)
        * smoothstep(0.005, 0.030, z)
    )

    # Curved white hip-wing crescent arches mapped in side (Z, Y) coordinates (hip_fit_diag.png!)
    hip_wing = np.zeros_like(y)
    in_hip_l = (y > 0.674) & (y < 0.746) & (x < -0.034) & (z > -0.018) & (z < 0.074) & (nx < 0.05)
    if in_hip_l.any():
        dl = sdf_polygon_2d(z[in_hip_l], y[in_hip_l], HIP_WING_L_ZY)
        x_fade = smoothstep(-0.034, -0.044, x[in_hip_l])
        hip_wing[in_hip_l] = np.maximum(hip_wing[in_hip_l], aa_mask(dl, 0.00048) * x_fade)
    in_hip_r = (y > 0.664) & (y < 0.736) & (x > 0.034) & (z > -0.016) & (z < 0.074) & (nx > -0.05)
    if in_hip_r.any():
        dr = sdf_polygon_2d(z[in_hip_r], y[in_hip_r], HIP_WING_R_ZY)
        x_fade = smoothstep(0.034, 0.044, x[in_hip_r])
        hip_wing[in_hip_r] = np.maximum(hip_wing[in_hip_r], aa_mask(dr, 0.00048) * x_fade)

    white_cutouts = np.clip(white_chest + white_back + white_shld + white_neck + hip_wing, 0.0, 1.0)
    black_m = np.clip(is_body * (1.0 - white_cutouts), 0.0, 1.0)

    # --- Sleek Magenta-Pink & White Halftone Vertical Side Stripes (zero knee kink!) ---
    # (a) Torso flanks (ribs/waist y in 0.71..0.875)
    torso_y = smoothstep(0.710, 0.740, y) * smoothstep(0.878, 0.858, y)
    torso_side_z = 0.011 - 0.007 * np.clip((y - 0.72) / 0.14, 0.0, 1.0)
    torso_half_w = 0.0080 - 0.0016 * np.clip((y - 0.74) / 0.12, 0.0, 1.0)
    dz_torso = np.abs(z - torso_side_z)
    lat_torso = smoothstep(0.50, 0.78, np.abs(nx)) * smoothstep(0.044, 0.056, np.abs(x))
    s_torso = smoothstep(torso_half_w + 0.0012, torso_half_w - 0.0012, dz_torso) * lat_torso * torso_y
    g_torso = np.clip(1.0 - dz_torso / (torso_half_w + 1e-5), 0.0, 1.0) * s_torso

    # (b) Per-leg outer lateral & inner medial sleek vertical stripes
    fx = np.interp(y, ys_tbl, f_cx)
    fz = np.interp(y, ys_tbl, f_cz)
    bx = np.interp(y, ys_tbl, b_cx)
    bz = np.interp(y, ys_tbl, b_cz)
    df = np.hypot(x - fx, z - fz)
    db = np.hypot(x - bx, z - bz)
    on_f = (df <= db).astype(np.float32)

    lz_off = np.abs(np.where(on_f > 0.5, z - fz, z - bz))
    outer_sign = np.where(on_f > 0.5, -1.0, 1.0)
    # Normal-aligned side stripe PLUS smooth geometric ribbon width clamp so bent knees/calves
    # keep a sleek uniform vertical band instead of flaring wide!
    t_leg = np.clip((y - 0.10) / 0.52, 0.0, 1.0)
    leg_y_mask = smoothstep(0.072, 0.100, y) * smoothstep(0.735, 0.695, y)
    n_out = nx * outer_sign
    half_w_out = 0.0068 + 0.0068 * t_leg
    outer_thresh = 0.87 + 0.04 * (1.0 - t_leg)
    s_leg_out = (
        smoothstep(outer_thresh - 0.04, outer_thresh + 0.02, n_out)
        * smoothstep(half_w_out + 0.0030, half_w_out - 0.0015, lz_off)
        * leg_y_mask
    )
    g_leg_out = np.clip((n_out - (outer_thresh - 0.03)) / 0.14, 0.0, 1.0) * s_leg_out

    # Sleek inner medial stripe (starts cleanly below crotch y=0.56!)
    inner_y_mask = smoothstep(0.088, 0.125, y) * smoothstep(0.565, 0.525, y)
    half_w_in = 0.0056 + 0.0044 * t_leg
    inner_thresh = 0.90 + 0.03 * (1.0 - t_leg)
    s_leg_in = (
        smoothstep(inner_thresh - 0.04, inner_thresh + 0.02, -n_out)
        * smoothstep(half_w_in + 0.0025, half_w_in - 0.0012, lz_off)
        * inner_y_mask
    )
    g_leg_in = np.clip((-n_out - (inner_thresh - 0.03)) / 0.12, 0.0, 1.0) * s_leg_in

    s_all = np.clip(
        np.maximum.reduce([s_torso, s_leg_out, s_leg_in])
        * (1.0 - hip_wing)
        * (1.0 - white_chest)
        * (1.0 - white_back),
        0.0,
        1.0,
    )
    g_all = np.maximum.reduce([g_torso, g_leg_out, g_leg_in])

    black[roi] = np.clip(black_m * (1.0 - s_all), 0.0, 1.0)
    stripe[roi] = s_all
    dot_grad[roi] = g_all
    seam_line[roi] = np.clip(np.maximum.reduce([chest_edge, back_edge, collar_v * 0.85]), 0.0, 1.0)
    return black, stripe, dot_grad, seam_line


def _build_single_sneaker(
    pos: np.ndarray,
    nrm: np.ndarray,
    rf: np.ndarray,
    rm: np.ndarray,
    valid: np.ndarray,
    region_mask: np.ndarray,
    origin: np.ndarray,
    fwd: np.ndarray,
    up: np.ndarray,
    side: np.ndarray,
    medial_sign: float,
) -> dict[str, np.ndarray]:
    """Paint razor-sharp sneaker component masks in SVD-fitted rigid local frame."""
    H, W = valid.shape
    keys = ("shoe", "outsole", "midsole", "pinstripe", "toecap", "laces", "tongue", "patch", "patch_star", "heel_strip", "piping", "eyelets")
    out = {k: np.zeros((H, W), dtype=np.float32) for k in keys}
    roi = valid & region_mask
    if not roi.any():
        return out

    d = pos[roi] - origin[None, :]
    u = d @ fwd
    v = d @ up
    w = d @ side
    aw = np.abs(w)

    collar_v = 0.078 - 0.004 * smoothstep(-0.085, -0.055, u) + 0.004 * smoothstep(-0.095, -0.108, u)
    tongue_bump = 0.008 * smoothstep(0.012, 0.007, aw) * smoothstep(-0.080, -0.068, u) * smoothstep(-0.042, -0.058, u)
    in_shoe = smoothstep(collar_v + tongue_bump + 0.0010, collar_v + tongue_bump - 0.0008, v)

    outsole = smoothstep(0.0045, 0.0034, v) * in_shoe
    midsole = smoothstep(0.0154, 0.0142, v) * (1.0 - outsole) * in_shoe
    pinstripe = smoothstep(0.00085, 0.00028, np.abs(v - 0.0146)) * in_shoe * (1.0 - outsole)
    toe_seam_u = 0.004 + 0.012 * np.clip((v - 0.015) / 0.025, 0.0, 1.0) ** 2
    toecap = smoothstep(toe_seam_u - 0.0008, toe_seam_u + 0.0008, u) * smoothstep(0.0135, 0.0155, v) * in_shoe

    # Tight crisp white instep tongue & razor-sharp cotton criss-cross laces (zero halo on eyelets!)
    instep_slope_v = 0.026 + np.clip((-u + 0.002) / 0.075, 0.0, 1.0) * 0.050
    in_instep = (
        smoothstep(-0.076, -0.070, u)
        * smoothstep(0.008, 0.002, u)
        * smoothstep(0.0138, 0.0110, aw)
        * smoothstep(instep_slope_v - 0.014, instep_slope_v - 0.006, v)
        * in_shoe
    )
    tongue = in_instep * smoothstep(0.0108, 0.0088, aw) * (1.0 - toecap) * smoothstep(collar_v + 0.001, collar_v - 0.002, v)
    t_lace = (u + 0.068) / 0.0125
    d_x1 = np.abs(np.mod(t_lace + w * 52.0, 1.0) - 0.5) * 2.0
    d_x2 = np.abs(np.mod(t_lace - w * 52.0, 1.0) - 0.5) * 2.0
    proc_x = np.maximum(smoothstep(0.24, 0.14, d_x1), smoothstep(0.24, 0.14, d_x2)) * smoothstep(0.0132, 0.0106, aw) * in_instep
    # Catch protruding sculpted bow loops & hanging lace ends (strictly raised ridges, NOT flat canvas wall!)
    r_shoe = rf[roi] + 0.45 * rm[roi]
    lace_ridge = smoothstep(2.0e-6, 5.2e-6, r_shoe) * in_instep * 0.45
    bow_zone = (
        smoothstep(-0.079, -0.072, u)
        * smoothstep(-0.032, -0.040, u)
        * smoothstep(0.033, 0.040, v)
        * smoothstep(0.086, 0.079, v)
        * smoothstep(0.009, 0.014, aw)
        * smoothstep(0.036, 0.028, aw)
        * smoothstep(1.2e-6, 3.8e-6, r_shoe)
        * in_shoe
    )
    # Also catch center bow knot cleanly at front of collar
    bow_knot = (
        smoothstep(-0.078, -0.071, u)
        * smoothstep(-0.045, -0.052, u)
        * smoothstep(0.058, 0.064, v)
        * smoothstep(0.082, 0.076, v)
        * smoothstep(0.019, 0.013, aw)
        * in_shoe
    )
    laces = (
        np.clip(np.maximum.reduce([proc_x * 0.98, lace_ridge, bow_zone * 0.98, bow_knot * 0.95]), 0.0, 1.0)
        * (1.0 - midsole)
        * (1.0 - outsole)
        * (1.0 - toecap * 0.7)
    )

    # Subtle crisp silver eyelets flanking the instep
    eyelet_m = np.zeros_like(u)
    for k in range(5):
        eu = -0.008 - k * 0.0145
        ev = 0.029 + k * 0.0096
        de_l = sdf_circle_2d(u, v, eu, ev, 0.0019)
        de_r = np.abs(aw - 0.0155)
        eyelet_m = np.maximum(eyelet_m, aa_mask(de_l, 0.00045) * smoothstep(0.0036, 0.0016, de_r))
    eyelets = eyelet_m * in_shoe * (1.0 - toecap) * (1.0 - midsole) * (1.0 - bow_zone)

    # Medial round white Converse ankle patch + razor-sharp teal ring & star!
    is_medial = smoothstep(0.010, 0.018, w * float(medial_sign))
    pu, pv = -0.082, 0.055
    d_patch = sdf_circle_2d(u, v, pu, pv, 0.0118)
    patch = aa_mask(d_patch, 0.00050) * is_medial * in_shoe * (1.0 - midsole)
    d_ring = np.abs(d_patch + 0.0021)
    star_ang = np.arctan2(v - pv, u - pu)
    star_r = np.hypot(u - pu, v - pv)
    star_rad = 0.0046 * (0.62 + 0.38 * np.cos(5.0 * (star_ang - 0.5 * np.pi)))
    patch_star = np.maximum(
        smoothstep(0.00072, 0.00024, d_ring),
        smoothstep(0.00042, -0.00042, star_r - star_rad),
    ) * patch

    # Remove skewed vertical heel stripe (keep heel clean solid teal canvas!)
    heel_strip = np.zeros_like(u)
    piping = smoothstep(0.0016, 0.0006, np.abs(v - collar_v)) * (1.0 - tongue) * (1.0 - bow_zone) * in_shoe

    out["shoe"][roi] = in_shoe
    out["outsole"][roi] = outsole
    out["midsole"][roi] = midsole
    out["pinstripe"][roi] = pinstripe
    out["toecap"][roi] = toecap
    out["laces"][roi] = laces
    out["tongue"][roi] = tongue
    out["patch"][roi] = patch
    out["patch_star"][roi] = patch_star
    out["heel_strip"][roi] = heel_strip
    out["piping"][roi] = piping
    out["eyelets"][roi] = eyelets
    return out


def build_sneaker_masks(
    pos: np.ndarray, nrm: np.ndarray, rf: np.ndarray, rm: np.ndarray, valid: np.ndarray
) -> dict[str, np.ndarray]:
    """Combine both planted (front) and lifted (rear) sneakers (Wave 1 SVD frames)."""
    pf_m = (pos[..., 1] < 0.13) & (pos[..., 2] > -0.075)
    planted = _build_single_sneaker(
        pos, nrm, rf, rm, valid, pf_m,
        origin=np.array([0.0150, 0.0043, 0.0888], dtype=np.float32),
        fwd=np.array([-0.0134, -0.1525, 0.9882], dtype=np.float32),
        up=np.array([-0.0520, 0.9871, 0.1516], dtype=np.float32),
        side=np.array([0.9986, 0.0493, 0.0212], dtype=np.float32),
        medial_sign=1.0,
    )

    rb_m = (pos[..., 2] < -0.145) & (pos[..., 1] < 0.23)
    rear = _build_single_sneaker(
        pos, nrm, rf, rm, valid, rb_m,
        origin=np.array([-0.0378, 0.0733, -0.2496], dtype=np.float32),
        fwd=np.array([0.0855, -0.9862, 0.1418], dtype=np.float32),
        up=np.array([0.5515, 0.1654, 0.8177], dtype=np.float32),
        side=np.array([0.8298, -0.0083, -0.5580], dtype=np.float32),
        medial_sign=-1.0,
    )

    return {k: np.clip(np.maximum(planted[k], rear[k]), 0.0, 1.0) for k in planted}


def save_fit_check(pos: np.ndarray, nrm: np.ndarray, rf: np.ndarray, rm: np.ndarray, valid: np.ndarray) -> None:
    """Verify new Catmull-Rom spline curves sit dead-on Wave 1 sculpted grooves."""
    rcomb = rf + 0.35 * rm
    rscale = 1.0 / (np.quantile(np.abs(rcomb[valid]), 0.96) + 1e-9)
    rv = np.clip(rcomb * rscale, -1.0, 1.0)
    ld = np.array([0.25, 0.35, 0.90], dtype=np.float32); ld /= np.linalg.norm(ld)
    shade = np.clip(0.42 + 0.58 * np.abs((nrm * ld).sum(-1)), 0.0, 1.0)
    vis = np.stack([
        shade * 0.65 + np.maximum(rv, 0) * 0.45,
        shade * 0.68 + np.maximum(rv, 0) * 0.85,
        shade * 0.72 + np.maximum(-rv, 0) * 0.85,
    ], axis=-1)
    pts, ns, vv = pos[valid], nrm[valid], vis[valid]

    def panel(view, xlim, ylim, w=760, h=540, z_keep=-0.05, title=""):
        if view == "front":
            u, v, d = pts[:, 0], pts[:, 1], pts[:, 2]; keep = ns[:, 2] > z_keep
        else:
            u, v, d = -pts[:, 0], pts[:, 1], -pts[:, 2]; keep = ns[:, 2] < -z_keep
        m = (u >= xlim[0]) & (u <= xlim[1]) & (v >= ylim[0]) & (v <= ylim[1]) & keep
        uu, vv_, dd, cc = u[m], v[m], d[m], vv[m]
        o = np.argsort(dd); uu, vv_, cc = uu[o], vv_[o], cc[o]
        s = min(w / (xlim[1] - xlim[0]), h / (ylim[1] - ylim[0]))
        ox = (w - int((xlim[1] - xlim[0]) * s)) // 2
        oy = (h - int((ylim[1] - ylim[0]) * s)) // 2
        img = np.full((h, w, 3), 24, dtype=np.uint8)
        px = np.clip(ox + ((uu - xlim[0]) * s).astype(np.int32), 0, w - 1)
        py = np.clip(oy + ((ylim[1] - vv_) * s).astype(np.int32), 0, h - 1)
        c8 = np.clip(cc * 255.0, 0, 255).astype(np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx * dx + dy * dy <= 1.2:
                    img[np.clip(py + dy, 0, h - 1), np.clip(px + dx, 0, w - 1)] = c8
        cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
        return img, (ox, oy, s, xlim, ylim)

    def draw_poly(img, xf, poly, color, flip_x=False, closed=True):
        ox, oy, s, xlim, ylim = xf
        arr = np.array(
            [[int(round(ox + ((-px if flip_x else px) - xlim[0]) * s)), int(round(oy + (ylim[1] - py) * s))] for px, py in poly],
            dtype=np.int32,
        ).reshape(-1, 1, 2)
        cv2.polylines(img, [arr], closed, color, 2, cv2.LINE_AA)

    p1, x1 = panel("front", (-0.052, 0.054), (0.996, 1.058), z_keep=0.05, title="V2 EYES FIT CHECK")
    draw_poly(p1, x1, EYE_L_OUTER_POLY, (255, 110, 190))
    draw_poly(p1, x1, EYE_R_OUTER_POLY, (255, 110, 190))

    p2, x2 = panel("front", (-0.110, 0.110), (0.838, 0.942), z_keep=-0.05, title="V2 CHEST YOKE FIT CHECK")
    draw_poly(p2, x2, CHEST_WHITE_YOKE_POLY, (255, 110, 190))

    p3, x3 = panel("back", (-0.110, 0.110), (0.840, 0.950), z_keep=-0.05, title="V2 BACK YOKE FIT CHECK")
    xs = np.linspace(-0.095, 0.095, 80)
    arch = [(float(xx), float(0.920 - 11.4 * (xx - 0.004) ** 2)) for xx in xs]
    draw_poly(p3, x3, arch, (255, 110, 190), flip_x=True, closed=False)

    p4, x4 = panel("front", (-0.105, 0.105), (0.658, 0.768), z_keep=-0.05, title="V2 HIPS (Z,Y ARC FIT)")
    # Hip wings are now mapped directly in side (Z, Y) coordinates (see hip_fit_diag.png)

    sheet = np.concatenate([np.concatenate([p1, p2], 1), np.concatenate([p3, p4], 1)], 0)
    out_p = OUT_DIR / "fit_check_wave1.png"
    Image.fromarray(sheet).save(out_p)
    print(f"[paint] Saved fit check: {out_p}")


def preview_masks(pos: np.ndarray, nrm: np.ndarray, valid: np.ndarray, albedo: np.ndarray) -> None:
    pts, ns, cols = pos[valid], nrm[valid], albedo[valid]

    def render(view, xlim, ylim, w=480, h=960, title="", dot_r=1):
        if view == "front":
            u, v, d = pts[:, 0], pts[:, 1], pts[:, 2]; keep = ns[:, 2] > -0.15
        elif view == "back":
            u, v, d = -pts[:, 0], pts[:, 1], -pts[:, 2]; keep = ns[:, 2] < 0.15
        elif view == "right":
            u, v, d = -pts[:, 2], pts[:, 1], pts[:, 0]; keep = ns[:, 0] > -0.15
        elif view == "left":
            u, v, d = pts[:, 2], pts[:, 1], -pts[:, 0]; keep = ns[:, 0] < 0.15
        else:
            raise ValueError(view)
        m = (u >= xlim[0]) & (u <= xlim[1]) & (v >= ylim[0]) & (v <= ylim[1]) & keep
        uu, vv, dd, cc = u[m], v[m], d[m], cols[m]
        o = np.argsort(dd); uu, vv, cc = uu[o], vv[o], cc[o]
        s = min(w / (xlim[1] - xlim[0]), h / (ylim[1] - ylim[0]))
        ox = (w - int((xlim[1] - xlim[0]) * s)) // 2
        oy = (h - int((ylim[1] - ylim[0]) * s)) // 2
        img = np.full((h, w, 3), 27, dtype=np.uint8)
        px = np.clip(ox + ((uu - xlim[0]) * s).astype(np.int32), 0, w - 1)
        py = np.clip(oy + ((ylim[1] - vv) * s).astype(np.int32), 0, h - 1)
        c8 = np.clip(cc * 255.0, 0, 255).astype(np.uint8)
        for dy in range(-dot_r, dot_r + 1):
            for dx in range(-dot_r, dot_r + 1):
                if dx * dx + dy * dy <= dot_r * dot_r + 0.5:
                    img[np.clip(py + dy, 0, h - 1), np.clip(px + dx, 0, w - 1)] = c8
        cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return img

    full = np.concatenate([
        render("front", (-0.18, 0.18), (-0.01, 1.14), 480, 960, "FRONT"),
        render("back",  (-0.18, 0.18), (-0.01, 1.14), 480, 960, "BACK"),
        render("right", (-0.16, 0.29), (-0.01, 1.14), 480, 960, "RIGHT +X"),
        render("left",  (-0.29, 0.16), (-0.01, 1.14), 480, 960, "LEFT -X"),
    ], axis=1)
    row_c = np.concatenate([
        render("front", (-0.11, 0.11), (0.91, 1.13), 480, 480, "HEAD/HOOD"),
        render("front", (-0.13, 0.13), (0.81, 0.96), 480, 480, "CHEST YOKE"),
        render("back",  (-0.13, 0.13), (0.81, 0.96), 480, 480, "BACK YOKE"),
        render("front", (0.095, 0.165), (0.49, 0.75), 480, 480, "L-ARM WEB"),
    ], axis=1)
    out_p = OUT_DIR / "mask_preview.png"
    Image.fromarray(np.concatenate([full, row_c], axis=0)).save(out_p)
    print(f"[paint] Saved mask preview: {out_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-masks", action="store_true")
    parser.add_argument("--fit-check", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    b = load_baked(BAKED_DIR)
    pos = b["pos"]
    nrm = b["normal_low"]
    rf = b["relief_fine"]
    rm = b["relief_med"]
    rc = b["relief_coarse"]
    valid = b["valid"]
    n_high = b["normal_high"]
    ao = b["ao"]
    H, W = valid.shape

    if args.fit_check:
        save_fit_check(pos, nrm, rf, rm, valid)
        return

    print("[paint] Healing baked normals (nrm_z < 0.35) & building ultra-smooth base...")
    n_healed, n_smooth, n_bad = heal_and_smooth_normals(n_high, valid, min_good_z=0.35)
    print(f"  healed_bad_n={n_bad:,} (post min_z={n_healed[valid, 2].min():.4f}, mean_z={n_healed[valid, 2].mean():.4f})")

    print("[paint] Building geometry-locked Wave 1 masks...")
    eye_rim, eye_lens, eye_rim_t = build_eye_masks(pos, nrm, valid)
    hood_int, hood_web, head_cav_zone = build_hood_masks(pos, nrm, ao, valid)
    arm_sleeve, arm_web, arm_reg = build_arm_masks(pos, nrm, rf, rm, valid)
    black_suit, side_stripe, stripe_grad, seam_line = build_torso_and_leg_masks(pos, nrm, valid, arm_reg)
    sn = build_sneaker_masks(pos, nrm, rf, rm, valid)

    # ------------------------------------------------------------------
    # Palette V2: silky solid pearl-white, sleek deep satin charcoal-black,
    # razor-sharp pink-magenta eyes & vivid cyan/magenta accents!
    # ------------------------------------------------------------------
    C_WHITE_LIT = hex_to_rgb("#F6F7FB")      # silky pearl-white (#F0F2F7 - #F7F8FB)
    C_WHITE_FOLD = hex_to_rgb("#DCE1EE")     # subtle cool lavender-grey fold depth
    C_SEAM_INK = hex_to_rgb("#C2C8DA")       # delicate crisp seam accent on white collar
    C_MASK_LENS = hex_to_rgb("#FCFDFF")      # 100% solid bright crisp white lens

    C_EYE_RIM_OUT = hex_to_rgb("#5A1230")    # crisp deep burgundy-magenta outer frame
    C_EYE_RIM_IN = hex_to_rgb("#A62B5C")     # vivid pink-magenta inner frame bevel

    C_HOOD_MAG = hex_to_rgb("#F24C9B")       # vivid vibrant magenta-pink hood lining
    C_HOOD_MAG_DP = hex_to_rgb("#C4266E")
    C_HOOD_WEB = hex_to_rgb("#62E6FF")       # razor-crisp cyan-aqua interior web lines

    C_BLK_SEAM = hex_to_rgb("#0B0D12")       # rich deep obsidian-charcoal micro-hex seam
    C_BLK_CELL = hex_to_rgb("#151822")       # sleek subtle satin micro-hex cell top

    C_STRIPE_WHITE = hex_to_rgb("#F4F6FA")   # crisp pearl-white side stripe base
    C_STRIPE_PINK = hex_to_rgb("#E02B7E")    # vivid saturated magenta-pink halftone print

    C_ARM_PINK = hex_to_rgb("#E63686")       # vivid magenta-pink forearm sleeve
    C_ARM_PINK_HI = hex_to_rgb("#F3529E")
    C_ARM_WEB = hex_to_rgb("#6AE8FF")        # razor-crisp cyan-ice web print

    C_SHOE_TEAL = hex_to_rgb("#248396")      # clean matte teal-turquoise canvas
    C_SHOE_TEAL_HI = hex_to_rgb("#359EB3")
    C_SHOE_WHITE = hex_to_rgb("#F0F2F7")     # crisp off-white rubber toe cap/midsole/patch
    C_SHOE_LACE = hex_to_rgb("#F7F9FC")      # crisp cotton white laces
    C_SHOE_SOLE = hex_to_rgb("#1D2128")      # dark charcoal rubber outsole
    C_SHOE_PIN = hex_to_rgb("#21262E")       # crisp Converse foxing pinstripe
    C_SHOE_EYELET = hex_to_rgb("#CBD2DC")    # clean matte silver eyelet ring
    C_SHOE_STAR = hex_to_rgb("#196474")

    # ------------------------------------------------------------------
    # Procedural 3D world-space micro-textures (silky smooth, ZERO dimples!)
    # ------------------------------------------------------------------
    print("[paint] Generating ultra-fine 3D procedural textures...")
    micro_var = fbm_3d(pos, freq=20.0, octaves=2, seed=7, valid_mask=valid)
    canvas_h, canvas_n = cloth_weave(pos, nrm, freq=420.0, strength=0.14, valid_mask=valid)

    # Sleek, subtle, uniform satin micro-hex weave (NO coarse holes/Swiss cheese!)
    hex_h, hex_cell, hex_edge, hex_n = hex_mesh(
        pos, nrm, freq=290.0, line_width=0.09, bevel=0.09, strength=0.16, valid_mask=valid
    )

    # Crisp magenta-pink halftone print along white side ribbons
    dot_rad_field = np.clip(0.22 + 0.78 * (1.0 - stripe_grad * 0.55), 0.0, 1.0)
    dots_val = benday_halftone(pos, nrm, freq=185.0, radius=0.40, dot_mask=dot_rad_field)

    # ------------------------------------------------------------------
    # Composite Albedo, Roughness, Metallic
    # ------------------------------------------------------------------
    print("[paint] Compositing PBR channels...")
    ao_soft = np.clip(ao, 0.0, 1.0)
    # 1. Silky solid pearl-white suit (zero dimples, zero lumpiness, subtle cool fold shading!)
    fold_amt = smoothstep(0.88, 0.32, ao_soft) * 0.58 + (1.0 - micro_var) * 0.025
    albedo = blend_layer(
        C_WHITE_LIT[None, None, :] * np.ones((H, W, 3), dtype=np.float32),
        C_WHITE_FOLD,
        np.clip(fold_amt, 0.0, 0.65),
    )
    albedo = blend_layer(albedo, C_SEAM_INK, seam_line * 0.65)
    # Clean satin sheen rough ~0.46 - 0.52 (centered at 0.49!)
    rough = np.full((H, W), 0.49, dtype=np.float32) + (micro_var - 0.5) * 0.025
    metal = np.full((H, W), 0.01, dtype=np.float32)

    # 2. Sleek uniform satin micro-hex obsidian-charcoal torso & legs (zero holes!)
    blk_col = blend_layer(
        C_BLK_SEAM[None, None, :] * np.ones((H, W, 3), dtype=np.float32),
        C_BLK_CELL,
        hex_cell * (0.85 + 0.15 * micro_var),
    )
    # Deep velvety satin rough ~0.395 - 0.440 (soft specular, rich deep black!)
    blk_rough = 0.440 - 0.045 * hex_cell + (micro_var - 0.5) * 0.012
    blk_metal = 0.02 + 0.01 * hex_cell
    albedo = blend_layer(albedo, blk_col, black_suit)
    rough = rough * (1.0 - black_suit) + blk_rough * black_suit
    metal = metal * (1.0 - black_suit) + blk_metal * black_suit

    # 3. Sleek crisp side halftone panels (white ribbon + vivid magenta-pink halftone dots!)
    stripe_col = blend_layer(
        C_STRIPE_WHITE[None, None, :] * np.ones((H, W, 3), dtype=np.float32),
        C_STRIPE_PINK,
        np.clip(dots_val * 0.90 + smoothstep(0.65, 0.96, 1.0 - stripe_grad) * 0.35, 0.0, 1.0),
    )
    albedo = blend_layer(albedo, stripe_col, side_stripe)
    rough = rough * (1.0 - side_stripe) + 0.46 * side_stripe
    metal = metal * (1.0 - side_stripe) + 0.02 * side_stripe

    # 4. Vivid magenta-pink hood interior lining + crisp cyan-aqua scalloped webs
    hood_base = blend_layer(
        C_HOOD_MAG_DP[None, None, :] * np.ones((H, W, 3), dtype=np.float32),
        C_HOOD_MAG,
        0.74 + 0.26 * ao_soft,
    )
    hood_col = blend_layer(hood_base, C_HOOD_WEB, hood_web)
    albedo = blend_layer(albedo, hood_col, hood_int)
    rough = rough * (1.0 - hood_int) + (0.56 - 0.12 * hood_web) * hood_int
    metal = metal * (1.0 - hood_int) + 0.01 * hood_int

    # 5. Vivid magenta-pink forearm sleeves with razor-crisp cyan-aqua webs
    arm_base = blend_layer(
        C_ARM_PINK[None, None, :] * np.ones((H, W, 3), dtype=np.float32),
        C_ARM_PINK_HI,
        0.45 + 0.20 * micro_var + 0.35 * ao_soft,
    )
    arm_col = blend_layer(arm_base, C_ARM_WEB, arm_web)
    albedo = blend_layer(albedo, arm_col, arm_sleeve)
    rough = rough * (1.0 - arm_sleeve) + (0.47 - 0.09 * arm_web) * arm_sleeve
    metal = metal * (1.0 - arm_sleeve) + (0.02 + 0.03 * arm_web) * arm_sleeve

    # 6. Razor-sharp pink-magenta eye frames + 100% solid bright white lenses
    rim_col = blend_layer(
        C_EYE_RIM_OUT[None, None, :] * np.ones((H, W, 3), dtype=np.float32),
        C_EYE_RIM_IN,
        np.clip(eye_rim_t, 0.0, 1.0),
    )
    albedo = blend_layer(albedo, rim_col, eye_rim)
    rough = rough * (1.0 - eye_rim) + 0.24 * eye_rim
    metal = metal * (1.0 - eye_rim) + 0.05 * eye_rim

    albedo = blend_layer(albedo, C_MASK_LENS, eye_lens)
    rough = rough * (1.0 - eye_lens) + 0.20 * eye_lens
    metal = metal * (1.0 - eye_lens) + 0.01 * eye_lens

    # Tight emissive: crisp bright white lenses + gentle bounce ONLY inside hood cavity
    # (saved separately with 3px dilation so ZERO WebGL mipmap halo!)
    emissive = np.zeros((H, W, 3), dtype=np.float32)
    emissive += (eye_lens > 0.08).astype(np.float32)[..., None] * eye_lens[..., None] * (hex_to_rgb("#EEF4FF") * 0.28)[None, None, :]
    hood_em_mask = (hood_int > 0.15).astype(np.float32) * hood_int
    hood_fill = hood_col * (0.14 + 0.05 * hood_web[..., None]) * hood_em_mask[..., None]
    emissive += hood_fill * (1.0 - eye_lens[..., None])

    # 7. Crisp teal-turquoise canvas high-top sneakers (smooth, clean, zero grit!)
    s_shoe = sn["shoe"]
    s_teal_col = blend_layer(
        C_SHOE_TEAL[None, None, :] * np.ones((H, W, 3), dtype=np.float32),
        C_SHOE_TEAL_HI,
        0.38 + 0.30 * canvas_h + 0.22 * micro_var,
    )
    albedo = blend_layer(albedo, s_teal_col, s_shoe)
    rough = rough * (1.0 - s_shoe) + 0.68 * s_shoe
    metal = metal * (1.0 - s_shoe) + 0.0 * s_shoe

    albedo = blend_layer(albedo, C_SHOE_WHITE, sn["tongue"] * 0.96)
    rough = rough * (1.0 - sn["tongue"] * 0.96) + 0.64 * (sn["tongue"] * 0.96)

    albedo = blend_layer(albedo, C_SHOE_WHITE, sn["piping"])
    albedo = blend_layer(albedo, C_SHOE_WHITE, sn["heel_strip"])
    albedo = blend_layer(albedo, C_SHOE_WHITE, sn["toecap"])
    rough = rough * (1.0 - sn["toecap"]) + 0.46 * sn["toecap"]

    albedo = blend_layer(albedo, C_SHOE_WHITE, sn["midsole"])
    rough = rough * (1.0 - sn["midsole"]) + 0.48 * sn["midsole"]
    albedo = blend_layer(albedo, C_SHOE_PIN, sn["pinstripe"] * 0.94)

    albedo = blend_layer(albedo, C_SHOE_SOLE, sn["outsole"])
    rough = rough * (1.0 - sn["outsole"]) + 0.78 * sn["outsole"]

    albedo = blend_layer(albedo, C_SHOE_EYELET, sn["eyelets"] * 0.92)
    rough = rough * (1.0 - sn["eyelets"] * 0.92) + 0.30 * (sn["eyelets"] * 0.92)
    metal = metal * (1.0 - sn["eyelets"] * 0.92) + 0.72 * (sn["eyelets"] * 0.92)

    albedo = blend_layer(albedo, C_SHOE_WHITE, sn["patch"])
    albedo = blend_layer(albedo, C_SHOE_STAR, sn["patch_star"])
    rough = rough * (1.0 - sn["patch"]) + 0.54 * sn["patch"]

    albedo = blend_layer(albedo, C_SHOE_LACE, sn["laces"])
    rough = rough * (1.0 - sn["laces"]) + 0.58 * sn["laces"]

    # Very light clean relief shading only on major sculpted seams (never pitted!)
    raised, recessed = cavity_mask(rf, rm, rc, gain=24000.0)
    seam_shade = 1.0 - recessed * 0.055 * (1.0 - eye_lens) * (1.0 - hood_int * 0.8) * (1.0 - black_suit * 0.65)
    albedo = np.clip(albedo * seam_shade[..., None], 0.0, 1.0)

    if args.preview_masks:
        preview_masks(pos, nrm, valid, albedo)
        return

    # ------------------------------------------------------------------
    # Silky-smooth normal map: ZERO scan dimples, ZERO holes, gentle hex weave!
    # ------------------------------------------------------------------
    print("[paint] Combining silky-smooth normal maps...")
    # Keep tiny bit of healed sculpted normal ONLY on major structural ridges
    major_detail = np.clip(
        np.maximum.reduce([
            eye_rim * 0.28,
            s_shoe * 0.20 * (1.0 - sn["toecap"] * 0.55) * (1.0 - sn["midsole"] * 0.55),
            arm_sleeve * 0.08,
            hood_int * 0.10,
            np.maximum(raised, recessed) * 0.16 * (1.0 - eye_lens),
        ]),
        0.0,
        0.32,
    )
    n_blend = n_smooth * (1.0 - major_detail[..., None]) + n_healed * major_detail[..., None]
    # Strongly flatten residual lumpiness across the smooth pearl-white & black suit!
    suit_flatness = np.clip(0.86 - 0.50 * major_detail, 0.45, 0.90)
    # 100% silky flat mask lenses
    suit_flatness = suit_flatness * (1.0 - eye_lens) + 0.98 * eye_lens
    n_clean = n_blend.copy()
    n_clean[..., 0] *= (1.0 - suit_flatness)
    n_clean[..., 1] *= (1.0 - suit_flatness)
    n_clean = _renorm_tangent_normals(n_clean, min_z=0.70)
    n_base = encode_normal_map(n_clean)

    # Gentle uniform satin micro-hex weave on black torso & legs (effective strength ~0.075!)
    n_with_hex = rnm_combine(n_base, hex_n, strength=0.24)
    n_final = n_base * (1.0 - black_suit[..., None]) + n_with_hex * black_suit[..., None]

    # Very subtle fine canvas weave on teal sneaker upper ONLY (smooth white rubber toe cap/midsole!)
    canvas_area = np.clip(s_shoe * (1.0 - sn["midsole"]) * (1.0 - sn["toecap"]) * (1.0 - sn["outsole"]) * (1.0 - sn["patch"]), 0.0, 1.0)
    n_with_canvas = rnm_combine(n_final, canvas_n, strength=0.28)
    n_final = n_final * (1.0 - canvas_area[..., None]) + n_with_canvas * canvas_area[..., None]

    # Enforce strict positive tangent Z across entire valid UV space
    n_final_vec = _renorm_tangent_normals(decode_normal_map(n_final), min_z=0.65)
    n_final = encode_normal_map(n_final_vec)

    # Targeted AO lift inside enclosed hood cavity + smooth AO floor so zero dirty pits!
    ao_out = ao_soft.copy()
    hood_ao_floor = 0.92 + 0.08 * ao_soft
    ao_out = ao_out * (1.0 - hood_int) + np.maximum(ao_out, hood_ao_floor) * hood_int
    cav_ao_floor = 0.80 + 0.20 * ao_soft
    ao_out = ao_out * (1.0 - head_cav_zone * (1.0 - hood_int)) + np.maximum(ao_out, cav_ao_floor) * (head_cav_zone * (1.0 - hood_int))
    ao_out = ao_out * (1.0 - eye_lens) + 1.0 * eye_lens

    print("[paint] Saving PBR textures (emissive tightly dilated to 3 px)...")
    maps_dir = OUT_DIR / "maps"
    saved = save_pbr_maps(
        maps_dir,
        albedo_rgb=albedo,
        ao=ao_out,
        roughness=rough,
        metallic=metal,
        normal_rgb=n_final,
        valid_mask=valid,
        emissive_rgb=None,  # save emissive manually with tight 3 px dilation!
        dilate_px=16,
        ao_lift=0.38,
    )
    em_tight = dilate_uv_map(np.clip(emissive, 0.0, 1.0), valid, pixels=3, fill_value=(0.0, 0.0, 0.0))
    p_em = maps_dir / "emissive.png"
    Image.fromarray((em_tight * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(p_em)
    saved["emissive"] = p_em

    # Report diagnostics
    n_xy_blk = np.hypot(n_final_vec[..., 0], n_final_vec[..., 1])[valid & (black_suit > 0.5)]
    n_xy_wht = np.hypot(n_final_vec[..., 0], n_final_vec[..., 1])[valid & (black_suit < 0.1) & (s_shoe < 0.1) & (arm_sleeve < 0.1)]
    print(f"[paint] Done in {time.monotonic() - t0:.1f}s -> {list(saved.keys())}")
    print(f"  final normal_z valid: min={n_final_vec[valid,2].min():.4f}, mean={n_final_vec[valid,2].mean():.4f}")
    print(f"  black hex |n_xy|: p50={np.quantile(n_xy_blk,0.5):.4f}, p95={np.quantile(n_xy_blk,0.95):.4f}, max={n_xy_blk.max():.4f}")
    print(f"  white suit |n_xy|: p50={np.quantile(n_xy_wht,0.5):.4f}, p95={np.quantile(n_xy_wht,0.95):.4f}")
    print(f"  black rough: p10={np.quantile(rough[valid&(black_suit>0.5)],0.1):.3f}, p90={np.quantile(rough[valid&(black_suit>0.5)],0.9):.3f}")
    print(f"  white rough: p10={np.quantile(rough[valid&(black_suit<0.1)&(s_shoe<0.1)],0.1):.3f}, p90={np.quantile(rough[valid&(black_suit<0.1)&(s_shoe<0.1)],0.9):.3f}")
    for label, arr in [
        ("eye_lens", eye_lens), ("eye_rim", eye_rim), ("hood_int", hood_int), ("hood_web", hood_web),
        ("arm_sleeve", arm_sleeve), ("arm_web", arm_web), ("black_suit", black_suit),
        ("side_stripe", side_stripe), ("sneaker", s_shoe), ("laces", sn["laces"]),
    ]:
        print(f"  coverage {label:12s}: {float((arr[valid] > 0.5).mean() * 100.0):5.2f}%")


if __name__ == "__main__":
    main()
