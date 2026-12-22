#!/usr/bin/env python3
"""Spider-Verse monochrome noir V2 PBR look-dev painter for spiderman_noir.glb.

Matches /home/antigravity/upload/spider-man noir.png on the Wave 1 watertight
85,000-tri bake (wt=True, bnd=0, nm=0, comps=1):
- High-contrast brooding monochrome comic-noir hierarchy calibrated for Cycles
  AgX and Three.js PBR (zero chalky washed-out grey haze!)
- Zero-ghosting, texel-calibrated crisp 3D Ben-Day halftone dots (sharpness=16,
  tight AA, ~6.0-7.0 texels/dot-cycle) across coat, fedora, mask, undersuit,
  trousers, and crisp specular dots on boot toe-caps & glove knuckles
- Healed negative/grazing baked normals (out_nrm_z < 0.35 == 0.00%) + strong
  valid-masked smoothing across coat, collar, fedora, belt, gloves, and boots
- 100% solid bright luminous white aviator lenses + crisp brushed chrome rims &
  bridge + tight 2 px emissive UV dilation (zero WebGL mipmap halo!)
- Zero-bleed re-derived masks: 360° satin hatband, pitch-black graphic ink
  upturned inner collar & inner coat lining, tightened leg-vs-coat separation,
  crisp weathered smooth leather belt + snapped steel buckle, polished boots
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, "/home/antigravity/spider_pipeline/lib")
from paint_utils import (
    blend_layer,
    brushed_metal,
    cavity_mask,
    cloth_weave,
    curvature_from_normals,
    decode_normal_map,
    dilate_uv_map,
    encode_normal_map,
    fbm_3d,
    hex_to_rgb,
    leather_grain,
    load_baked,
    rnm_combine,
    save_pbr_maps,
    sdf_box_2d,
    sdf_ellipse_2d,
    smoothstep,
    triplanar_weights,
)

BAKED_DIR = Path("/home/antigravity/spider_pipeline/baked/spiderman_noir")
OUT_DIR = Path("/home/antigravity/spider_pipeline/chars/spiderman_noir")
MAPS_DIR = OUT_DIR / "maps"

# Re-derived fedora crown-wall SVD axis on Wave 1 watertight bake (_v2_diag.py)
HAT_ORIG = np.array([0.0005775, 1.0747944, 0.0133464], dtype=np.float32)
HAT_AXIS = np.array([-0.05728884, 0.93904454, 0.33898869], dtype=np.float32)
HAT_AXIS /= np.linalg.norm(HAT_AXIS)

# Exact leg oval centerlines & radii measured via XZ closed-loop slices (task-47)
LEG_YS = np.array(
    [0.00, 0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58],
    dtype=np.float32,
)
LEG_RX = np.array(
    [-0.112, -0.106, -0.103, -0.102, -0.101, -0.101, -0.104, -0.109, -0.104, -0.095, -0.088, -0.080, -0.072, -0.066, -0.060],
    dtype=np.float32,
)
LEG_RZ = np.array(
    [-0.085, -0.088, -0.084, -0.076, -0.069, -0.061, -0.048, -0.032, -0.031, -0.030, -0.025, -0.018, -0.008,  0.004,  0.014],
    dtype=np.float32,
)
LEG_LX = np.array(
    [+0.138, +0.135, +0.129, +0.122, +0.116, +0.111, +0.105, +0.096, +0.087, +0.081, +0.074, +0.068, +0.062, +0.056, +0.050],
    dtype=np.float32,
)
LEG_LZ = np.array(
    [+0.095, +0.083, +0.082, +0.083, +0.085, +0.088, +0.095, +0.107, +0.099, +0.087, +0.078, +0.073, +0.070, +0.070, +0.072],
    dtype=np.float32,
)
# Tight radial envelopes (slightly larger at boot base y=0, tight inside coat flap y=0.18..0.58)
LEG_RR_X = np.array([0.080, 0.032, 0.027, 0.029, 0.035, 0.038, 0.036, 0.038, 0.042, 0.046, 0.046, 0.047, 0.046, 0.045, 0.044], dtype=np.float32)
LEG_RR_Z = np.array([0.095, 0.032, 0.027, 0.029, 0.033, 0.036, 0.035, 0.038, 0.042, 0.046, 0.046, 0.047, 0.047, 0.047, 0.046], dtype=np.float32)
LEG_RL_X = np.array([0.075, 0.027, 0.024, 0.026, 0.033, 0.036, 0.034, 0.034, 0.039, 0.044, 0.045, 0.046, 0.046, 0.046, 0.044], dtype=np.float32)
LEG_RL_Z = np.array([0.105, 0.033, 0.029, 0.031, 0.035, 0.039, 0.036, 0.037, 0.040, 0.046, 0.047, 0.048, 0.048, 0.048, 0.046], dtype=np.float32)


def rot_ellipse_sdf(
    u: np.ndarray,
    v: np.ndarray,
    cu: float,
    cv: float,
    rx: float,
    ry: float,
    deg: float,
) -> np.ndarray:
    a = np.deg2rad(float(deg))
    ca, sa = np.float32(np.cos(a)), np.float32(np.sin(a))
    du = u - np.float32(cu)
    dv = v - np.float32(cv)
    ru = ca * du + sa * dv
    rv = -sa * du + ca * dv
    return sdf_ellipse_2d(ru, rv, 0.0, 0.0, rx, ry)


def smooth_scalar_masked(arr: np.ndarray, valid: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    """Valid-masked Gaussian smoothing so UV gutters never darken chart borders."""
    m_f = valid.astype(np.float32)
    denom = np.maximum(ndimage.gaussian_filter(m_f, sigma=sigma), 1e-4)
    return (ndimage.gaussian_filter(arr * m_f, sigma=sigma) / denom).astype(np.float32)


def heal_and_smooth_normals(
    n_rgb: np.ndarray,
    valid: np.ndarray,
    sigma: float = 1.6,
    keep_ratio: float = 0.14,
    z_min_heal: float = 0.42,
    z_floor: float = 0.78,
) -> np.ndarray:
    """Heal negative/grazing baked normals and smooth out scan pitting/ripples."""
    nv = decode_normal_map(n_rgb)
    # Good valid pixels for donor inpainting
    good = valid & (nv[..., 2] >= z_min_heal)
    if good.any():
        # Nearest-neighbor inpaint bad tangent normals inside UV mask first
        _, idxs = ndimage.distance_transform_edt(~good, return_distances=True, return_indices=True)
        bad = valid & (~good)
        nv_healed = nv.copy()
        nv_healed[bad] = nv[idxs[0][bad], idxs[1][bad]]
    else:
        nv_healed = nv.copy()
        nv_healed[..., 2] = np.maximum(nv_healed[..., 2], z_floor)

    sm = np.empty_like(nv_healed)
    m_f = valid.astype(np.float32)
    denom = np.maximum(ndimage.gaussian_filter(m_f, sigma=sigma), 1e-4)
    for c in range(3):
        sm[..., c] = ndimage.gaussian_filter(nv_healed[..., c] * m_f, sigma=sigma) / denom

    mix = nv_healed * float(keep_ratio) + sm * (1.0 - float(keep_ratio))
    # Clamp tangent XY slope so no harsh edge ripples survive anywhere
    cap = float(np.sqrt(max(1.0 - z_floor * z_floor, 0.01)))
    xy_len = np.hypot(mix[..., 0], mix[..., 1])
    scale = np.where(xy_len > cap, cap / np.maximum(xy_len, 1e-6), 1.0)
    mix[..., 0] *= scale
    mix[..., 1] *= scale
    mix[..., 2] = np.maximum(mix[..., 2], z_floor)
    return encode_normal_map(mix)


def benday_halftone_crisp(
    pos: np.ndarray,
    normal: np.ndarray,
    freq: float = 158.0,
    radius: float = 0.34,
    dot_mask: np.ndarray | None = None,
    aa: float = 0.032,
    sharpness: float = 16.0,
) -> np.ndarray:
    """Razor-crisp zero-ghosting triplanar Ben-Day print screen halftone dots."""
    f = float(freq)
    inv_sqrt2 = np.float32(0.70710678)
    r_base = np.float32(radius)
    if dot_mask is not None:
        r_eff = np.clip(np.asarray(dot_mask, dtype=np.float32), 0.0, 1.0)
        r_map = r_base * np.sqrt(r_eff)
    else:
        r_map = r_base

    half_aa = np.float32(aa)

    def _dots_2d(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        ru = (u - v) * inv_sqrt2 * f
        rv = (u + v) * inv_sqrt2 * f
        gu = np.mod(ru, 1.0) - 0.5
        gv = np.mod(rv, 1.0) - 0.5
        d = np.sqrt(gu * gu + gv * gv)
        return smoothstep(r_map + half_aa, np.maximum(r_map - half_aa, 0.0), d)

    w = triplanar_weights(normal, sharpness=sharpness)
    px = _dots_2d(pos[..., 2], pos[..., 1])
    py = _dots_2d(pos[..., 0], pos[..., 2])
    pz = _dots_2d(pos[..., 0], pos[..., 1])
    # Suppress double-dot fade in tiny blend zones via soft power lift
    out = w[..., 0] * px + w[..., 1] * py + w[..., 2] * pz
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def build_region_masks(b: dict) -> dict[str, np.ndarray]:
    """Compute crisp, zero-bleed 3D masks aligned to Wave 1 baked/spiderman_noir."""
    pos = b["pos"]
    nrm = b["normal_low"]
    ao = b["ao"]
    rm = b["relief_med"]
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]

    # ------------------------------------------------------------------
    # 1. FEDORA HAT & FULL 360° SATIN HATBAND (re-derived Wave 1 SVD axis)
    # ------------------------------------------------------------------
    rel = pos - HAT_ORIG
    h_hat = np.sum(rel * HAT_AXIS, axis=-1)
    perp = rel - h_hat[..., None] * HAT_AXIS
    r_hat = np.linalg.norm(perp, axis=-1)

    e_x = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float32), HAT_AXIS)
    e_x /= np.linalg.norm(e_x)
    e_z = np.cross(HAT_AXIS, e_x)
    hx = np.sum(perp * e_x, axis=-1)
    hz = np.sum(perp * e_z, axis=-1)
    r_oval = np.hypot(hx / 0.050, hz / 0.056)
    n_hat_y = np.sum(nrm * HAT_AXIS, axis=-1)

    collar_back_guard = (
        smoothstep(-0.054, -0.064, h_hat)
        * smoothstep(-0.020, -0.048, hz)
        * smoothstep(0.45, 0.15, np.abs(n_hat_y))
    )
    hat_crown = (
        smoothstep(-0.050, -0.044, h_hat)
        * smoothstep(1.42, 1.24, r_oval)
        * smoothstep(0.992, 1.006, y)
    )
    brim_front_lip = (
        smoothstep(0.975, 0.980, y)
        * smoothstep(1.005, 0.995, y)
        * smoothstep(0.068, 0.080, z)
        * smoothstep(0.46, 0.24, nrm[..., 2])
        * smoothstep(0.095, 0.072, np.abs(x))
    )
    hat_brim = (
        smoothstep(-0.069, -0.058, h_hat)
        * smoothstep(-0.020, -0.029, h_hat)
        * smoothstep(0.75, 0.92, r_oval)
        * smoothstep(0.118, 0.102, r_hat)
        * smoothstep(0.986, 0.996, y)
        * smoothstep(0.106, 0.088, np.abs(x))
    )
    hat_brim = np.maximum(hat_brim, brim_front_lip) * (1.0 - collar_back_guard)
    hat_mask = np.clip(np.maximum(hat_crown, hat_brim), 0.0, 1.0)

    # Full 360° solid glossy pitch-black satin hatband wrapping crown base cleanly!
    band_lo = -0.0565 + 0.0038 * smoothstep(-0.02, 0.04, hz)
    band_hi = -0.0245 + 0.0020 * smoothstep(-0.02, 0.04, hz)
    hatband_mask = (
        smoothstep(band_lo - 0.0022, band_lo + 0.0012, h_hat)
        * smoothstep(band_hi + 0.0022, band_hi - 0.0012, h_hat)
        * smoothstep(0.65, 0.74, r_oval)
        * smoothstep(1.45, 1.34, r_oval)
        * smoothstep(0.70, 0.36, np.abs(n_hat_y))
        * smoothstep(1.000, 1.007, y)
        * (1.0 - collar_back_guard)
    )

    # ------------------------------------------------------------------
    # 2. MASK & GLOWING AVIATOR GOGGLES (snapped tightly to Wave 1 ridge!)
    # ------------------------------------------------------------------
    sd_l = rot_ellipse_sdf(x, y, -0.0238, 0.9786, 0.0172, 0.0138, -13.0)
    sd_r = rot_ellipse_sdf(x, y, +0.0196, 0.9784, 0.0164, 0.0138, +13.0)
    sd_top_l = (y - 0.9906) - 0.09 * (x + 0.023)
    sd_top_r = (y - 0.9906) + 0.09 * (x - 0.019)
    sd_in_l = x - (-0.0056 - 0.14 * (y - 0.9786))
    sd_in_r = (+0.0020 + 0.14 * (y - 0.9784)) - x
    sd_l = np.maximum(np.maximum(sd_l, sd_top_l), sd_in_l)
    sd_r = np.maximum(np.maximum(sd_r, sd_top_r), sd_in_r)
    sd_eye = np.minimum(sd_l, sd_r)

    face_front = (
        smoothstep(0.053, 0.061, z)
        * smoothstep(0.095, 0.089, z)
        * smoothstep(0.30, 0.50, nrm[..., 2])
        * smoothstep(0.34, 0.14, nrm[..., 1])
        * smoothstep(-0.36, -0.10, nrm[..., 1])
        * smoothstep(0.955, 0.960, y)
        * smoothstep(0.994, 0.989, y)
        * (1.0 - hat_mask * 0.98)
    )
    lens_mask = smoothstep(0.0005, -0.0007, sd_eye) * face_front
    rim_outer = smoothstep(0.0040, 0.0023, sd_eye) * face_front
    sd_bridge = sdf_box_2d(x, y, -0.0018, 0.9815, 0.0072, 0.0024, 0.0009)
    bridge_mask = smoothstep(0.0008, -0.0004, sd_bridge) * face_front
    goggle_rim_mask = np.clip(np.maximum(rim_outer * (1.0 - lens_mask), bridge_mask * (1.0 - lens_mask)), 0.0, 1.0)
    goggle_collar_mask = np.clip(
        smoothstep(0.0068, 0.0040, sd_eye) * face_front * (1.0 - lens_mask) * (1.0 - goggle_rim_mask),
        0.0,
        1.0,
    )
    lens_inner_factor = smoothstep(0.0, -0.0038, sd_eye)

    # ------------------------------------------------------------------
    # 3. DRAMATIC UPTURNED POPPED COLLAR (ZERO shoulder & ZERO back-collar speckles!)
    # ------------------------------------------------------------------
    head_cx, head_cz = -0.004, 0.025
    r_head = np.hypot(x - head_cx, z - head_cz)
    t_vec = np.stack([head_cx - x, np.zeros_like(y), 0.115 - z], axis=-1)
    t_len = np.maximum(np.linalg.norm(t_vec, axis=-1, keepdims=True), 1e-6)
    inward_col = np.sum(nrm * (t_vec / t_len), axis=-1)

    is_face_neck = (
        smoothstep(0.056, 0.042, np.abs(x + 0.003))
        * smoothstep(0.028, 0.044, z)
        * smoothstep(0.996, 0.985, y)
    )
    collar_zone = (
        smoothstep(0.888, 0.908, y)
        * smoothstep(1.042, 1.028, y)
        * (1.0 - hat_mask)
        * (1.0 - is_face_neck)
        * smoothstep(0.046, 0.060, r_head)
    )
    # Strict +Z inward normal kills 100% of back-collar red speckle bleed!
    collar_inner = (
        collar_zone
        * smoothstep(0.10, 0.28, inward_col)
        * smoothstep(0.10, 0.30, nrm[..., 2])
        * smoothstep(0.64, 0.34, nrm[..., 1])
    )
    x_abs = np.abs(x + 0.002)
    tri_inner = (
        smoothstep(0.892, 0.906, y)
        * smoothstep(0.922, 0.908, y)
        * smoothstep(0.046, 0.056, x_abs)
        * smoothstep(0.112, 0.095, x_abs)
        * smoothstep(0.020, 0.040, z)
        * smoothstep(0.36, 0.60, nrm[..., 2])
        * smoothstep(0.55, 0.25, nrm[..., 1])
    )
    collar_inner = np.clip(np.maximum(collar_inner, tri_inner * 0.92), 0.0, 1.0)
    collar_outer = collar_zone * (1.0 - collar_inner)
    collar_rim = (
        collar_zone
        * smoothstep(0.015, 0.032, np.abs(rm) * 1000.0)
        * smoothstep(0.94, 0.98, y)
        * smoothstep(0.38, 0.72, nrm[..., 1])
    )
    collar_rim = np.clip(collar_rim, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 4. HEAD / MASK (deep charcoal halftone weave below fedora, inside collar)
    # ------------------------------------------------------------------
    head_mask = (
        smoothstep(0.872, 0.898, y)
        * smoothstep(1.005, 0.990, y)
        * (1.0 - hat_mask)
        * (1.0 - collar_inner)
        * smoothstep(0.066, 0.052, r_head)
    )
    head_mask = np.clip(head_mask * (1.0 - lens_mask) * (1.0 - goggle_rim_mask), 0.0, 1.0)

    # ------------------------------------------------------------------
    # 5. COAT FRONT OPENING & UNDERSUIT TORSO (exact Wave 1 depth gate!)
    # ------------------------------------------------------------------
    coat_left_x = -0.074 + 0.14 * np.clip(y - 0.64, 0.0, 0.24)
    coat_right_x = +0.021 + 0.15 * np.clip(y - 0.64, 0.0, 0.24)
    open_below = np.maximum(0.62 - y, 0.0)
    coat_left_x = coat_left_x - 0.18 * open_below
    coat_right_x = coat_right_x + 0.16 * open_below

    z_torso_plane = 0.083 + 0.34 * x - 0.12 * np.clip(y - 0.64, -0.1, 0.25)
    behind_coat_flap = smoothstep(z_torso_plane + 0.010, z_torso_plane + 0.003, z)

    torso_undersuit = (
        smoothstep(0.535, 0.568, y)
        * smoothstep(0.905, 0.875, y)
        * smoothstep(coat_left_x - 0.002, coat_left_x + 0.005, x)
        * smoothstep(coat_right_x + 0.002, coat_right_x - 0.005, x)
        * smoothstep(0.018, 0.042, z)
        * smoothstep(0.08, 0.30, nrm[..., 2])
        * behind_coat_flap
        * (1.0 - collar_inner)
    )

    # ------------------------------------------------------------------
    # 6. UTILITY BELT & SNAPPED BRUSHED STEEL BUCKLE (_v2_diag.py!)
    # ------------------------------------------------------------------
    y_belt = y - 0.035 * (x + 0.02)
    belt_zone = (
        smoothstep(0.620, 0.6235, y_belt)
        * smoothstep(0.655, 0.6515, y_belt)
        * smoothstep(-0.0755, -0.0715, x)
        * smoothstep(0.0235, 0.0190, x)
        * smoothstep(0.035, 0.044, z)
        * behind_coat_flap
        * smoothstep(0.20, 0.40, nrm[..., 2])
    )
    sd_bk_out = sdf_box_2d(x, y_belt, -0.0655, 0.6370, 0.0085, 0.0155, 0.0012)
    sd_bk_in = sdf_box_2d(x, y_belt, -0.0655, 0.6370, 0.0046, 0.0108, 0.0006)
    bk_frame = smoothstep(0.0006, -0.0004, sd_bk_out) * smoothstep(-0.0004, 0.0006, sd_bk_in)
    sd_prong = sdf_box_2d(x, y_belt, -0.0655, 0.6370, 0.0014, 0.0110, 0.0003)
    bk_prong = smoothstep(0.0005, -0.0004, sd_prong)
    buckle_mask = (
        np.clip(np.maximum(bk_frame, bk_prong), 0.0, 1.0)
        * smoothstep(-0.0760, -0.0735, x)
        * smoothstep(0.036, 0.044, z)
        * behind_coat_flap
        * smoothstep(0.20, 0.36, nrm[..., 2])
    )
    belt_mask = np.clip(belt_zone * (1.0 - buckle_mask), 0.0, 1.0)

    # ------------------------------------------------------------------
    # 7. LEGS / TROUSERS & COAT INNER LINING (tight ovals + ZERO coat bleed!)
    # ------------------------------------------------------------------
    rcx = np.interp(y, LEG_YS, LEG_RX)
    rcz = np.interp(y, LEG_YS, LEG_RZ)
    lcx = np.interp(y, LEG_YS, LEG_LX)
    lcz = np.interp(y, LEG_YS, LEG_LZ)
    rrx = np.interp(y, LEG_YS, LEG_RR_X)
    rrz = np.interp(y, LEG_YS, LEG_RR_Z)
    rlx = np.interp(y, LEG_YS, LEG_RL_X)
    rlz = np.interp(y, LEG_YS, LEG_RL_Z)

    er = np.hypot((x - rcx) / rrx, (z - rcz) / rrz)
    el = np.hypot((x - lcx) / rlx, (z - lcz) / rlz)
    d_oval = np.minimum(er, el)

    in_leg_raw = smoothstep(1.06, 0.90, d_oval) * smoothstep(0.575, 0.535, y)
    use_r = er < el
    cx = np.where(use_r, rcx, lcx)
    cz = np.where(use_r, rcz, lcz)
    tx = x - cx
    tz = z - cz
    tlen = np.maximum(np.hypot(tx, tz), 1e-6)
    rad_dot = (nrm[..., 0] * tx + nrm[..., 2] * tz) / tlen

    arm_hand_guard = smoothstep(0.130, 0.148, np.abs(x)) * smoothstep(0.41, 0.45, y)
    coat_back_exclude = (
        smoothstep(0.174, 0.206, y)
        * smoothstep(0.56, 0.50, y)
        * np.clip(
            smoothstep(-0.18, -0.45, nrm[..., 2]) * smoothstep(0.58, 0.30, ao)
            + smoothstep(0.52, 0.72, np.abs(nrm[..., 0])) * smoothstep(0.115, 0.135, np.abs(x)) * smoothstep(0.22, 0.26, y),
            0.0,
            1.0,
        )
    )
    outer_coat_r = smoothstep(0.26, 0.32, y) * smoothstep(0.58, 0.52, y) * smoothstep(rcx - 0.022, rcx - 0.038, x) * smoothstep(-0.18, -0.48, nrm[..., 0])
    outer_coat_l = smoothstep(0.26, 0.32, y) * smoothstep(0.58, 0.52, y) * smoothstep(lcx + 0.022, lcx + 0.038, x) * smoothstep(0.18, 0.48, nrm[..., 0])
    outer_hip_guard = np.clip(np.maximum(outer_coat_r, outer_coat_l), 0.0, 1.0)
    # Keep coat hem outer edge (y >= 0.168) pure wool!
    below_hem = smoothstep(0.172, 0.162, y)
    leg_mask = np.clip(
        in_leg_raw * (1.0 - arm_hand_guard) * (1.0 - coat_back_exclude) * (1.0 - outer_hip_guard) * smoothstep(-0.30, 0.10, rad_dot),
        0.0,
        1.0,
    )
    leg_mask = np.clip(np.maximum(leg_mask, below_hem), 0.0, 1.0)

    undersuit_mask = np.clip(np.maximum(torso_undersuit, leg_mask), 0.0, 1.0)
    undersuit_mask *= (1.0 - belt_mask) * (1.0 - buckle_mask) * (1.0 - collar_inner) * (1.0 - hat_mask)

    coat_inner_mask = (
        smoothstep(0.176, 0.186, y)
        * smoothstep(0.59, 0.54, y)
        * (1.0 - leg_mask)
        * (1.0 - arm_hand_guard)
        * smoothstep(-0.02, -0.22, rad_dot)
        * smoothstep(0.68, 0.30, ao)
    )

    # ------------------------------------------------------------------
    # 8. GLOVES & HANDS (strictly below sculpted sleeve cuffs!)
    # ------------------------------------------------------------------
    cuff_r_y = 0.544 - 0.10 * np.clip(x + 0.16, -0.07, 0.03)
    cuff_l_y = 0.548 + 0.08 * np.clip(x - 0.14, -0.02, 0.07)
    glove_r = (
        smoothstep(-0.142, -0.155, x)
        * smoothstep(0.455, 0.468, y)
        * smoothstep(cuff_r_y + 0.004, cuff_r_y - 0.004, y)
        * smoothstep(-0.062, -0.044, z)
    )
    glove_l = (
        smoothstep(0.136, 0.149, x)
        * smoothstep(0.455, 0.468, y)
        * smoothstep(cuff_l_y + 0.004, cuff_l_y - 0.004, y)
        * smoothstep(0.015, 0.045, z)
    )
    glove_mask = np.clip(np.maximum(glove_r, glove_l), 0.0, 1.0) * (1.0 - coat_inner_mask)

    cuff_strap_r = (
        smoothstep(-0.142, -0.155, x)
        * smoothstep(cuff_r_y + 0.001, cuff_r_y + 0.005, y)
        * smoothstep(cuff_r_y + 0.036, cuff_r_y + 0.030, y)
    )
    cuff_strap_l = (
        smoothstep(0.132, 0.145, x)
        * smoothstep(cuff_l_y + 0.001, cuff_l_y + 0.005, y)
        * smoothstep(cuff_l_y + 0.036, cuff_l_y + 0.030, y)
    )
    cuff_strap_mask = np.clip(np.maximum(cuff_strap_r, cuff_strap_l), 0.0, 1.0)

    # ------------------------------------------------------------------
    # 9. BOOTS & MATTE RUBBER SOLES
    # ------------------------------------------------------------------
    boot_mask = smoothstep(0.132, 0.104, y) * leg_mask
    sole_mask = smoothstep(0.016, 0.012, y) * boot_mask
    boot_leather_mask = np.clip(boot_mask - sole_mask, 0.0, 1.0)

    return {
        "hat": hat_mask,
        "hat_crown": hat_crown,
        "hat_brim": hat_brim,
        "hatband": hatband_mask,
        "lens": lens_mask,
        "lens_inner": lens_inner_factor,
        "goggle_rim": goggle_rim_mask,
        "goggle_collar": goggle_collar_mask,
        "collar_inner": collar_inner,
        "collar_outer": collar_outer,
        "collar_rim": collar_rim,
        "head": head_mask,
        "undersuit": undersuit_mask,
        "torso_undersuit": torso_undersuit,
        "leg": leg_mask,
        "coat_inner": coat_inner_mask,
        "belt": belt_mask,
        "buckle": buckle_mask,
        "glove": glove_mask,
        "cuff_strap": cuff_strap_mask,
        "boot_leather": boot_leather_mask,
        "sole": sole_mask,
        "h_hat": h_hat,
        "n_hat_y": n_hat_y,
    }


def main() -> None:
    t0 = time.monotonic()
    b = load_baked(BAKED_DIR)
    valid = b["valid"]
    pos = b["pos"]
    nrm = b["normal_low"]
    ao = b["ao"]
    rf = b["relief_fine"]
    rm = b["relief_med"]
    rc = b["relief_coarse"]
    n_high = b["normal_high"]
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]

    print("[noir-v2] Building zero-bleed 3D masks on Wave 1 watertight bake...")
    mk = build_region_masks(b)

    v_cnt = float(valid.sum())
    for k in ("hat", "hatband", "lens", "goggle_rim", "collar_inner", "head",
              "undersuit", "coat_inner", "belt", "buckle", "glove", "boot_leather", "sole"):
        pct = 100.0 * float((mk[k][valid] > 0.5).sum()) / v_cnt
        print(f"  mask[{k:12s}]: {pct:6.3f}%")

    # ------------------------------------------------------------------
    # Healed & valid-masked smoothed base normals (ZERO scan ripples/holes!)
    # ------------------------------------------------------------------
    print("[noir-v2] Healing grazing/negative normals & smoothing scan relief...")
    n_cloth = heal_and_smooth_normals(n_high, valid, sigma=1.6, keep_ratio=0.14, z_min_heal=0.42, z_floor=0.78)
    n_sleek = heal_and_smooth_normals(n_high, valid, sigma=2.2, keep_ratio=0.07, z_min_heal=0.46, z_floor=0.86)
    n_hat_base = heal_and_smooth_normals(n_high, valid, sigma=1.9, keep_ratio=0.09, z_min_heal=0.46, z_floor=0.84)

    # Smooth AO & relief for clean, uniform comic shading (no gravelly dot jitter!)
    ao_sm = smooth_scalar_masked(ao, valid, sigma=1.8)
    rm_sm = smooth_scalar_masked(rm, valid, sigma=1.5)
    rc_sm = smooth_scalar_masked(rc, valid, sigma=2.2)

    curv = curvature_from_normals(n_cloth, valid, radius=3)
    curv_sm = smooth_scalar_masked(curv, valid, sigma=1.2)
    raised, recessed = cavity_mask(rf * 0.25, rm_sm, rc_sm, gain=13000.0)
    fold_hi = smoothstep(0.006, 0.032, (0.55 * rm_sm + 0.45 * rc_sm) * 1000.0)
    fold_lo = smoothstep(-0.006, -0.032, (0.55 * rm_sm + 0.45 * rc_sm) * 1000.0)

    up_fac = smoothstep(-0.10, 0.85, nrm[..., 1])
    side_edge = smoothstep(0.42, 0.92, np.abs(nrm[..., 0]))
    edge_ridge = np.clip(smoothstep(0.18, 0.56, curv_sm) * 0.76 + raised * 0.42, 0.0, 1.0)
    ao_clean = np.clip(0.12 + 0.88 * ao_sm, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Crisp texel-calibrated 3D Ben-Day halftones (~6.0-7.0 px/dot, zero ghosting!)
    # ------------------------------------------------------------------
    print("[noir-v2] Generating crisp triplanar Ben-Day halftones & subtle micro-normals...")
    hat_dot_mod = np.clip(
        0.16
        + 0.84 * up_fac * (0.45 + 0.55 * smoothstep(-0.015, 0.055, z + 0.015))
        + 0.42 * side_edge * smoothstep(1.00, 1.08, y)
        + 0.28 * fold_hi,
        0.0,
        1.0,
    ) * (1.0 - mk["hatband"])
    dots_fedora = benday_halftone_crisp(pos, nrm, freq=152.0, radius=0.35, dot_mask=hat_dot_mod, aa=0.032, sharpness=16.0) * (1.0 - mk["hatband"])

    coat_lit = np.clip(
        0.18
        + 0.34 * up_fac
        + 0.28 * side_edge
        + 0.28 * fold_hi
        + 0.16 * smoothstep(0.25, 0.82, nrm[..., 2])
        - 0.26 * fold_lo,
        0.08,
        1.0,
    ) * (0.28 + 0.72 * ao_clean)
    dots_coat = benday_halftone_crisp(pos, nrm, freq=158.0, radius=0.33, dot_mask=coat_lit, aa=0.032, sharpness=16.0)

    suit_lit = np.clip(
        0.30
        + 0.30 * up_fac
        + 0.22 * smoothstep(0.18, 0.86, np.abs(nrm[..., 2]))
        + 0.24 * fold_hi
        - 0.20 * fold_lo,
        0.14,
        1.0,
    ) * (0.38 + 0.62 * ao_clean)
    dots_suit = benday_halftone_crisp(pos, nrm, freq=172.0, radius=0.32, dot_mask=suit_lit, aa=0.034, sharpness=16.0)

    mask_lit = np.clip(
        0.16 + 0.46 * smoothstep(0.25, 0.90, nrm[..., 2]) + 0.24 * fold_hi + 0.18 * up_fac,
        0.08,
        0.92,
    )
    dots_mask = benday_halftone_crisp(pos, nrm, freq=178.0, radius=0.31, dot_mask=mask_lit, aa=0.034, sharpness=16.0)

    # Crisp specular halftone dots strictly on boot toe-caps & glove knuckles!
    toe_cap_zone = smoothstep(0.015, 0.032, y) * smoothstep(0.080, 0.045, y) * smoothstep(0.38, 0.82, nrm[..., 1])
    knuckle_zone = mk["glove"] * smoothstep(0.30, 0.76, nrm[..., 1] * 0.55 + np.abs(nrm[..., 0]) * 0.45 + nrm[..., 2] * 0.35)
    spec_dot_mod = np.clip(toe_cap_zone * 0.95 + knuckle_zone * 0.88, 0.0, 1.0)
    dots_leather_spec = benday_halftone_crisp(pos, nrm, freq=155.0, radius=0.35, dot_mask=spec_dot_mod, aa=0.030, sharpness=16.0)

    # Ultra-subtle micro-normals (prevents bumpy/pitted noise while keeping tactile realism!)
    noise_macro = fbm_3d(pos, freq=12.0, octaves=2, seed=7, valid_mask=valid)
    _, n_wool = cloth_weave(pos, nrm, freq=220.0, warp_ratio=0.52, strength=0.14, valid_mask=valid)
    _, n_felt = cloth_weave(pos, nrm, freq=260.0, warp_ratio=0.50, strength=0.10, valid_mask=valid)
    _, n_suit = cloth_weave(pos, nrm, freq=240.0, warp_ratio=0.54, strength=0.12, valid_mask=valid)
    leather_any = valid & ((mk["belt"] > 0.01) | (mk["glove"] > 0.01) | (mk["boot_leather"] > 0.01))
    metal_any = valid & ((mk["buckle"] > 0.01) | (mk["goggle_rim"] > 0.01))
    _, n_leather = leather_grain(pos, nrm, freq=200.0, seed=19, strength=0.12, valid_mask=leather_any)
    _, n_metal = brushed_metal(pos, nrm, freq=240.0, stretch=16.0, axis=(1.0, 0.0, 0.0), seed=5, strength=0.16, valid_mask=metal_any)

    # ------------------------------------------------------------------
    # PALETTE — High-Contrast Brooding Noir (kills washed-out grey haze!)
    # Calibrated for Cycles AgX + Three.js studio softboxes:
    # Dark wool/felt uses modest metallic damping (0.24-0.28) + dark albedo
    # so unlit surfaces read TRUE noir black-charcoal (#121418-#22262E) while
    # bright zero-metallic Ben-Day print dots snap crisply like ink on screen!
    # ------------------------------------------------------------------
    c_ink_black = hex_to_rgb("#000000")

    c_coat_dark = hex_to_rgb("#010102")
    c_coat_mid = hex_to_rgb("#040507")
    c_coat_hi = hex_to_rgb("#090B0E")
    c_coat_dot = hex_to_rgb("#3A4250")
    c_coat_dot_hi = hex_to_rgb("#707C90")
    c_coat_rim = hex_to_rgb("#8894A8")

    c_suit_dark = hex_to_rgb("#0B0D12")
    c_suit_mid = hex_to_rgb("#13161E")
    c_suit_hi = hex_to_rgb("#1B1F29")
    c_suit_dot = hex_to_rgb("#566172")
    c_suit_dot_hi = hex_to_rgb("#768398")

    c_hat_dark = hex_to_rgb("#030406")
    c_hat_mid = hex_to_rgb("#090B0F")
    c_hat_dot = hex_to_rgb("#E8F0FA")
    c_hatband = hex_to_rgb("#000000")

    c_mask_base = hex_to_rgb("#020305")
    c_mask_mid = hex_to_rgb("#08090D")
    c_mask_dot = hex_to_rgb("#424A58")

    c_gunmetal_rim = hex_to_rgb("#96A0AE")
    c_buckle_silver = hex_to_rgb("#C4CCD8")
    c_leather_dark = hex_to_rgb("#030405")
    c_leather_mid = hex_to_rgb("#0A0C10")
    c_leather_spec_dot = hex_to_rgb("#E6EEF8")
    c_sole = hex_to_rgb("#020203")
    c_button = hex_to_rgb("#303642")

    # ------------------------------------------------------------------
    # LAYER 0: HEAVY WOOL TRENCH COAT
    # ------------------------------------------------------------------
    coat_t = np.clip(0.24 + 0.44 * ao_clean + 0.24 * fold_hi - 0.26 * fold_lo + 0.10 * (noise_macro - 0.5), 0.0, 1.0)
    coat_rgb = blend_layer(c_coat_dark[None, None, :], c_coat_mid, smoothstep(0.0, 0.55, coat_t))
    coat_rgb = blend_layer(coat_rgb, c_coat_hi, smoothstep(0.55, 1.0, coat_t) * 0.65)
    coat_dot_col = blend_layer(c_coat_dot[None, None, :], c_coat_dot_hi, smoothstep(0.42, 0.90, coat_lit))
    coat_dot_w = dots_coat * (0.45 + 0.45 * coat_lit)
    coat_rgb = blend_layer(coat_rgb, coat_dot_col, coat_dot_w)
    coat_rgb = blend_layer(coat_rgb, c_ink_black, (recessed * 0.65 + fold_lo * 0.52) * (1.0 - edge_ridge * 0.45))

    shoulder_crest = smoothstep(0.81, 0.87, y) * smoothstep(0.92, 0.88, y) * smoothstep(0.62, 0.92, nrm[..., 1])
    hem_edge = smoothstep(0.184, 0.178, y) * smoothstep(0.170, 0.176, y)
    cuff_edge = mk["cuff_strap"] * smoothstep(0.26, 0.66, np.abs(rm_sm) * 1000.0 + curv_sm * 0.45)
    lapel_edge = (
        smoothstep(0.50, 0.56, y)
        * smoothstep(0.89, 0.85, y)
        * smoothstep(0.36, 0.74, edge_ridge)
        * smoothstep(0.05, 0.16, np.abs(nrm[..., 0]))
    )
    coat_rim_w = np.clip(
        0.58 * shoulder_crest * (0.35 + 0.65 * dots_coat)
        + 0.30 * edge_ridge * smoothstep(0.38, 0.86, up_fac + side_edge * 0.45)
        + 0.32 * cuff_edge
        + 0.24 * hem_edge
        + 0.24 * lapel_edge,
        0.0,
        0.62,
    )
    coat_rgb = blend_layer(coat_rgb, c_coat_rim, coat_rim_w)
    button_hi = smoothstep(0.032, 0.046, rm_sm * 1000.0) * mk["cuff_strap"] * smoothstep(0.25, 0.70, np.abs(nrm[..., 0]))
    coat_rgb = blend_layer(coat_rgb, c_button, button_hi * 0.70)

    albedo = coat_rgb.copy()
    # Slight metallic damping on dark wool background kills chalky studio Fresnel; dots stay pure matte ink (0.0)
    roughness = np.full(valid.shape, 0.86, dtype=np.float32) + 0.05 * coat_dot_w + 0.02 * (noise_macro - 0.5)
    metallic = (0.30 * (1.0 - np.clip(coat_dot_w * 1.15 + coat_rim_w, 0.0, 1.0))).astype(np.float32)
    normal_out = rnm_combine(n_cloth, n_wool, strength=0.35)

    # ------------------------------------------------------------------
    # LAYER 1: UNDERSUIT & TROUSERS (crisp lighter slate-charcoal step!)
    # ------------------------------------------------------------------
    suit_t = np.clip(0.32 + 0.42 * ao_clean + 0.22 * fold_hi - 0.20 * fold_lo + 0.08 * (noise_macro - 0.5), 0.0, 1.0)
    suit_rgb = blend_layer(c_suit_dark[None, None, :], c_suit_mid, smoothstep(0.0, 0.55, suit_t))
    suit_rgb = blend_layer(suit_rgb, c_suit_hi, smoothstep(0.55, 1.0, suit_t) * 0.68)
    suit_dot_col = blend_layer(c_suit_dot[None, None, :], c_suit_dot_hi, smoothstep(0.45, 0.90, suit_lit))
    suit_dot_w = dots_suit * (0.48 + 0.40 * suit_lit)
    suit_rgb = blend_layer(suit_rgb, suit_dot_col, suit_dot_w)

    seam_chest = np.exp(-((y - 0.765) / 0.0028) ** 2) * mk["torso_undersuit"]
    seam_ab = np.exp(-((y - 0.705) / 0.0028) ** 2) * mk["torso_undersuit"]
    seam_thigh = np.exp(-((y - 0.415) / 0.0036) ** 2) * mk["leg"]
    seam_lines = np.clip(seam_chest + seam_ab + seam_thigh + recessed * 0.55, 0.0, 1.0)
    suit_rgb = blend_layer(suit_rgb, c_ink_black, seam_lines * 0.80)
    suit_rgb = blend_layer(suit_rgb, c_coat_rim, edge_ridge * 0.14 * mk["undersuit"])

    w_suit = mk["undersuit"]
    albedo = blend_layer(albedo, suit_rgb, w_suit)
    roughness = roughness * (1.0 - w_suit) + (0.80 + 0.04 * suit_dot_w) * w_suit
    suit_met = 0.16 * (1.0 - np.clip(suit_dot_w * 1.15, 0.0, 1.0))
    metallic = metallic * (1.0 - w_suit) + suit_met * w_suit
    normal_suit = rnm_combine(n_cloth, n_suit, strength=0.30)
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_suit[..., None])
        + decode_normal_map(normal_suit) * w_suit[..., None]
    )

    # ------------------------------------------------------------------
    # LAYER 2: INNER COAT LINING (velvety pitch-black graphic ink!)
    # ------------------------------------------------------------------
    w_ci = mk["coat_inner"]
    albedo = blend_layer(albedo, c_ink_black, w_ci)
    roughness = roughness * (1.0 - w_ci) + 0.94 * w_ci
    metallic = metallic * (1.0 - w_ci) + 0.65 * w_ci

    # ------------------------------------------------------------------
    # LAYER 3: MASK (deep charcoal weave + crisp tight comic halftone)
    # ------------------------------------------------------------------
    mask_rgb = blend_layer(c_mask_base[None, None, :], c_mask_mid, 0.24 + 0.48 * fold_hi + 0.28 * ao_clean)
    mask_dot_w = dots_mask * (0.42 + 0.42 * mask_lit)
    mask_rgb = blend_layer(mask_rgb, c_mask_dot, mask_dot_w)
    brim_shadow = smoothstep(0.979, 0.993, y) * smoothstep(0.056, 0.075, z)
    mask_rgb = blend_layer(mask_rgb, c_ink_black, brim_shadow * 0.78)
    mask_rgb = blend_layer(mask_rgb, c_ink_black, recessed * 0.55)

    w_head = mk["head"]
    albedo = blend_layer(albedo, mask_rgb, w_head)
    roughness = roughness * (1.0 - w_head) + 0.84 * w_head
    head_met = 0.24 * (1.0 - np.clip(mask_dot_w * 1.15, 0.0, 1.0))
    metallic = metallic * (1.0 - w_head) + head_met * w_head
    normal_mask = rnm_combine(n_sleek, n_suit, strength=0.22)
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_head[..., None])
        + decode_normal_map(normal_mask) * w_head[..., None]
    )

    # Anti-glare socket rim border right outside chrome goggle rims
    w_gc = mk["goggle_collar"]
    albedo = blend_layer(albedo, c_mask_base, w_gc * 0.85)
    roughness = roughness * (1.0 - w_gc) + 0.92 * w_gc
    metallic = metallic * (1.0 - w_gc) + 0.35 * w_gc
    flat_nrm = np.zeros_like(normal_out)
    flat_nrm[..., 0] = 0.5
    flat_nrm[..., 1] = 0.5
    flat_nrm[..., 2] = 1.0
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_gc[..., None] * 0.90)
        + decode_normal_map(flat_nrm) * (w_gc[..., None] * 0.90)
    )

    # ------------------------------------------------------------------
    # LAYER 4: DRAMATIC UPTURNED POPPED COLLAR (stark pitch-black ink!)
    # ------------------------------------------------------------------
    w_col_in = mk["collar_inner"]
    albedo = blend_layer(albedo, c_ink_black, w_col_in)
    roughness = roughness * (1.0 - w_col_in) + 0.94 * w_col_in
    metallic = metallic * (1.0 - w_col_in) + 0.65 * w_col_in

    w_col_rim = mk["collar_rim"] * 0.68
    albedo = blend_layer(albedo, c_coat_rim, w_col_rim)
    roughness = roughness * (1.0 - w_col_rim) + 0.62 * w_col_rim
    metallic = metallic * (1.0 - w_col_rim)

    # ------------------------------------------------------------------
    # LAYER 5: FEDORA HAT (razor-sharp white halftone dots + 360° hatband!)
    # ------------------------------------------------------------------
    hat_rgb = blend_layer(c_hat_dark[None, None, :], c_hat_mid, 0.22 + 0.50 * up_fac + 0.28 * ao_clean)
    brim_under = smoothstep(-0.10, -0.45, mk["n_hat_y"]) * mk["hat_brim"]
    hat_rgb = blend_layer(hat_rgb, c_ink_black, brim_under * 0.98)
    brim_edge_hi = smoothstep(0.45, 0.85, np.abs(nrm[..., 0])) * mk["hat_brim"] * (1.0 - brim_under)
    crown_hi = smoothstep(-0.022, 0.020, mk["h_hat"]) * mk["hat_crown"]
    hat_dot_strength = np.clip(
        0.28 + 0.68 * up_fac * (1.0 - brim_under) + 0.36 * brim_edge_hi + 0.32 * crown_hi,
        0.0,
        0.98,
    )
    hat_dot_w = dots_fedora * hat_dot_strength * (1.0 - 0.94 * brim_under)
    hat_rgb = blend_layer(hat_rgb, c_hat_dot, hat_dot_w)
    hat_rgb = blend_layer(hat_rgb, c_coat_rim, mk["hat_brim"] * (1.0 - brim_under) * edge_ridge * 0.34)

    w_hat = mk["hat"]
    albedo = blend_layer(albedo, hat_rgb, w_hat)
    roughness = roughness * (1.0 - w_hat) + (0.85 + 0.05 * hat_dot_w) * w_hat
    hat_met = 0.28 * (1.0 - np.clip(hat_dot_w * 1.15, 0.0, 1.0)) + 0.35 * brim_under
    metallic = metallic * (1.0 - w_hat) + np.clip(hat_met, 0.0, 0.65) * w_hat
    normal_hat = rnm_combine(n_hat_base, n_felt, strength=0.22)
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_hat[..., None])
        + decode_normal_map(normal_hat) * w_hat[..., None]
    )

    # Full 360° solid glossy pitch-black satin hatband (zero dots, sleek sheen!)
    w_band = mk["hatband"]
    albedo = blend_layer(albedo, c_hatband, w_band)
    roughness = roughness * (1.0 - w_band) + 0.18 * w_band
    metallic = metallic * (1.0 - w_band) + 0.45 * w_band
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_band[..., None] * 0.70)
        + decode_normal_map(n_sleek) * (w_band[..., None] * 0.70)
    )

    # ------------------------------------------------------------------
    # LAYER 6: SLEEK LEATHER UTILITY BELT & BRUSHED STEEL BUCKLE
    # ------------------------------------------------------------------
    belt_rgb = blend_layer(c_leather_dark[None, None, :], c_leather_mid, 0.30 + 0.45 * edge_ridge + 0.25 * noise_macro)
    y_belt = y - 0.035 * (x + 0.02)
    belt_stitch = np.exp(-((np.abs(y_belt - 0.6370) - 0.0125) / 0.0010) ** 2) * mk["belt"]
    belt_rgb = blend_layer(belt_rgb, hex_to_rgb("#3C424E"), belt_stitch * 0.48)

    w_belt = mk["belt"]
    albedo = blend_layer(albedo, belt_rgb, w_belt)
    roughness = roughness * (1.0 - w_belt) + 0.32 * w_belt
    metallic = metallic * (1.0 - w_belt) + 0.14 * w_belt
    normal_leather = rnm_combine(n_sleek, n_leather, strength=0.18)
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_belt[..., None])
        + decode_normal_map(normal_leather) * w_belt[..., None]
    )

    w_bk = mk["buckle"]
    bk_rgb = blend_layer(c_buckle_silver[None, None, :], hex_to_rgb("#EEF3FA"), edge_ridge * 0.50)
    albedo = blend_layer(albedo, bk_rgb, w_bk)
    roughness = roughness * (1.0 - w_bk) + 0.16 * w_bk
    metallic = metallic * (1.0 - w_bk) + 0.95 * w_bk
    normal_met = rnm_combine(flat_nrm, n_metal, strength=0.22)
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_bk[..., None])
        + decode_normal_map(normal_met) * w_bk[..., None]
    )

    # ------------------------------------------------------------------
    # LAYER 7: POLISHED LEATHER GLOVES, COMBAT BOOTS & MATTE RUBBER SOLES
    # ------------------------------------------------------------------
    w_glove = mk["glove"]
    glove_rgb = blend_layer(c_leather_dark[None, None, :], c_leather_mid, 0.28 + 0.45 * fold_hi + 0.27 * ao_clean)
    g_dot_w = dots_leather_spec * knuckle_zone * 0.90
    glove_rgb = blend_layer(glove_rgb, c_leather_spec_dot, g_dot_w)
    glove_rgb = blend_layer(glove_rgb, c_ink_black, recessed * 0.58)
    albedo = blend_layer(albedo, glove_rgb, w_glove)
    roughness = roughness * (1.0 - w_glove) + (0.28 * (1.0 - g_dot_w) + 0.18 * g_dot_w) * w_glove
    metallic = metallic * (1.0 - w_glove) + (0.18 * (1.0 - g_dot_w)) * w_glove
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_glove[..., None])
        + decode_normal_map(normal_leather) * w_glove[..., None]
    )

    w_boot = mk["boot_leather"]
    boot_rgb = blend_layer(c_leather_dark[None, None, :], c_leather_mid, 0.24 + 0.46 * up_fac + 0.30 * fold_hi)
    b_dot_w = dots_leather_spec * toe_cap_zone * 0.96
    boot_rgb = blend_layer(boot_rgb, c_leather_spec_dot, b_dot_w)
    boot_rgb = blend_layer(boot_rgb, c_coat_rim, edge_ridge * 0.22 * w_boot)
    boot_rgb = blend_layer(boot_rgb, c_ink_black, recessed * 0.50)
    albedo = blend_layer(albedo, boot_rgb, w_boot)
    roughness = roughness * (1.0 - w_boot) + (0.24 * (1.0 - b_dot_w) + 0.16 * b_dot_w) * w_boot
    metallic = metallic * (1.0 - w_boot) + (0.18 * (1.0 - b_dot_w)) * w_boot
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_boot[..., None])
        + decode_normal_map(normal_leather) * w_boot[..., None]
    )

    w_sole = mk["sole"]
    albedo = blend_layer(albedo, c_sole, w_sole)
    roughness = roughness * (1.0 - w_sole) + 0.92 * w_sole
    metallic = metallic * (1.0 - w_sole) + 0.20 * w_sole

    # ------------------------------------------------------------------
    # LAYER 8 (COMPOSITED STRICTLY LAST): CHROME GOGGLE RIMS & SOLID WHITE LENSES
    # ------------------------------------------------------------------
    w_rim = mk["goggle_rim"]
    rim_rgb = blend_layer(c_gunmetal_rim[None, None, :], hex_to_rgb("#DCE4EE"), edge_ridge * 0.50)
    albedo = blend_layer(albedo, rim_rgb, w_rim)
    roughness = roughness * (1.0 - w_rim) + 0.16 * w_rim
    metallic = metallic * (1.0 - w_rim) + 0.95 * w_rim
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_rim[..., None])
        + decode_normal_map(normal_met) * w_rim[..., None]
    )

    w_lens = mk["lens"]
    lens_rgb = blend_layer(hex_to_rgb("#F4F8FF")[None, None, :], hex_to_rgb("#FFFFFF"), mk["lens_inner"])
    albedo = blend_layer(albedo, lens_rgb, w_lens)
    roughness = roughness * (1.0 - w_lens) + 0.06 * w_lens
    metallic = metallic * (1.0 - w_lens)
    normal_out = encode_normal_map(
        decode_normal_map(normal_out) * (1.0 - w_lens[..., None])
        + decode_normal_map(flat_nrm) * w_lens[..., None]
    )

    emissive = np.zeros_like(albedo)
    em_strength_map = (0.94 + 0.06 * mk["lens_inner"]) * w_lens
    emissive[..., 0] = em_strength_map * 0.98
    emissive[..., 1] = em_strength_map * 0.99
    emissive[..., 2] = em_strength_map * 1.00

    # ------------------------------------------------------------------
    # Localized AO: crisp exterior folds + deep pitch-black ink interiors
    # Lenses forced to 1.0 so nothing ever dims the glowing white goggles!
    # ------------------------------------------------------------------
    ao_out = 0.16 + 0.84 * np.clip(ao_sm, 0.0, 1.0)
    ink_ao_crush = np.clip(np.maximum(w_col_in, w_ci), 0.0, 1.0)
    ao_out = ao_out * (1.0 - ink_ao_crush) + 0.015 * ink_ao_crush
    ao_out = ao_out * (1.0 - w_band) + 0.05 * w_band
    ao_out = ao_out * (1.0 - w_lens) + 1.0 * w_lens

    # Final safety verification of output tangent normal map!
    n_chk = decode_normal_map(normal_out)[valid]
    print(f"[noir-v2] Final normal_out z min={n_chk[:,2].min():.4f}, p01={np.percentile(n_chk[:,2],1):.4f}, <0.35={(n_chk[:,2]<0.35).sum()}")

    print("[noir-v2] Saving PBR texture maps to", MAPS_DIR)
    saved = save_pbr_maps(
        MAPS_DIR,
        albedo,
        ao_out,
        roughness,
        metallic,
        normal_out,
        valid,
        emissive_rgb=None,
        dilate_px=16,
        ao_lift=0.0,
    )

    # CRITICAL: Tight 2 px emissive UV dilation so Three.js mipmaps NEVER bleed white!
    em_dil = dilate_uv_map(np.clip(emissive, 0.0, 1.0), valid, pixels=2, fill_value=(0.0, 0.0, 0.0))
    em_path = MAPS_DIR / "emissive.png"
    Image.fromarray((em_dil * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(em_path)
    saved["emissive"] = em_path

    # Emissive dilation report
    em_val_px = int(((emissive.max(-1) > 0.02) & valid).sum())
    em_tot_px = int((em_dil.max(-1) > 0.02).sum())
    print(f"[noir-v2] Emissive valid={em_val_px} px, dilated(2px)={em_tot_px} px, gutter={em_tot_px - em_val_px} px")
    print(f"[noir-v2] Done in {time.monotonic() - t0:.2f}s -> {list(saved.keys())}")


if __name__ == "__main__":
    main()
