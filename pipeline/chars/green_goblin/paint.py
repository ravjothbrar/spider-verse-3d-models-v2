#!/usr/bin/env python3
"""Procedural 3D-space AAA PBR painter for Green Goblin (green_goblin.glb) — v5.

Major Face, Teeth, Goggles, Hood & Surface-Sharpness Overhaul on the new
Wave 1 watertight 84,860-tri smooth bake:
1. Head-local orthonormal basis (u, v, w) locked directly to the sculpted
   face/goggles/nose/mouth/chin on lowpoly_uv.glb (yaw=27, pitch=-8, roll=-8.5).
2. Clean weathered Willem Dafoe likeness (#C89F82-#DAB699 peach-tan skin,
   subtle natural blush, cheekbones, laugh lines, philtrum, nostrils, chin cleft,
   subtle skin-pore roughness 0.44-0.54) with ZERO muddy brown smears and ZERO
   purple hood bleed onto skin.
3. Crisp iconic grinning teeth: gleaming ivory-white upper/lower teeth arch
   (#EFEAE0, subtle curved tooth-by-tooth dividers + gumline shadow, rough 0.22)
   framed inside a deep dark recessed mouth cavity (#1E0C10) with crisp defined
   upper/lower lip borders (#A46D5E / #B87D6B) matching the sculpted smirk.
4. Razor-sharp dark aviator goggles: smooth dark glossy reflective lenses
   (#0D1318-#18242C, rough 0.08, metallic 0.18, subtle sky horizon sheen,
   zero bumpy scan normals), crisp thin gunmetal metallic rims (#6E7580-#9BA4B0,
   metallic 0.88, rough 0.24), clean nose bridge, and temple straps.
5. Razor-clean purple tattered hood opening + deep overhang shadow separating
   rich plum-purple woven cloth folds (#2C1B3D-#5E4176) cleanly from the face.
6. Valid-masked normal smoothing + inverted-normal healing (heals n_high.z<0.22
   inside hood cave & creases) + smoother metallic glider/suit surfaces with
   zero gravelly scan speckle, crisp bronze ribs (zero hex bleed), sharper mint
   forward nose thruster bars, and re-centered bronze/lime pumpkin bomb.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

LIB_DIR = Path("/home/antigravity/spider_pipeline/lib")
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

from paint_utils import (
    blend_layer,
    brushed_metal,
    cavity_mask,
    cloth_weave,
    curvature_from_normals,
    decode_normal_map,
    encode_normal_map,
    fbm_3d,
    front_back_mask,
    hex_mesh,
    hex_to_rgb,
    leather_grain,
    load_baked,
    rnm_combine,
    save_pbr_maps,
    smoothstep,
)

BAKED_DIR = Path("/home/antigravity/spider_pipeline/baked/green_goblin")
OUT_DIR = Path("/home/antigravity/spider_pipeline/chars/green_goblin")


def smooth_valid_scalar(arr: np.ndarray, valid: np.ndarray, sigma: float = 1.4) -> np.ndarray:
    """Normalized convolution Gaussian smoothing restricted to valid UV texels."""
    m = valid.astype(np.float32)
    num = ndimage.gaussian_filter(arr.astype(np.float32) * m, sigma=sigma, mode="nearest")
    den = ndimage.gaussian_filter(m, sigma=sigma, mode="nearest")
    return np.where(valid & (den > 1e-5), num / np.maximum(den, 1e-5), arr).astype(np.float32)


def heal_and_smooth_normal(
    n_rgb: np.ndarray,
    valid: np.ndarray,
    sigma: float = 1.2,
    z_thresh: float = 0.25,
) -> np.ndarray:
    """Heal negative/grazing baked tangent normals (cave/crease flips) & smooth."""
    nv = decode_normal_map(n_rgb)
    # Replace inverted/extreme grazing baked normals with flat tangent normal (0,0,1)
    # before smoothing so they don't poison neighboring texels.
    good = valid & (nv[..., 2] >= z_thresh)
    flat = np.zeros_like(nv)
    flat[..., 2] = 1.0
    nv_clean = np.where(good[..., None], nv, flat)
    out = np.empty_like(nv)
    if sigma > 0.0:
        # Weight smoothing by good texels so healed areas smoothly inherit surrounding curvature
        w = good.astype(np.float32)
        den = ndimage.gaussian_filter(w, sigma=sigma, mode="nearest")
        for c in range(3):
            num = ndimage.gaussian_filter(nv_clean[..., c] * w, sigma=sigma, mode="nearest")
            out[..., c] = np.where(valid & (den > 1e-4), num / np.maximum(den, 1e-4), flat[..., c])
    else:
        out = nv_clean
    # Ensure positive Z hemisphere for clean Cycles shading
    out[..., 2] = np.maximum(out[..., 2], 0.25)
    return encode_normal_map(out)


def box_mask_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    xr: tuple[float, float] | None = None,
    yr: tuple[float, float] | None = None,
    zr: tuple[float, float] | None = None,
    sx: float = 0.008,
    sy: float = 0.008,
    sz: float = 0.008,
) -> np.ndarray:
    m = np.ones_like(x, dtype=np.float32)
    if xr is not None:
        m *= smoothstep(xr[0] - sx, xr[0] + sx, x) * smoothstep(xr[1] + sx, xr[1] - sx, x)
    if yr is not None:
        m *= smoothstep(yr[0] - sy, yr[0] + sy, y) * smoothstep(yr[1] + sy, yr[1] - sy, y)
    if zr is not None:
        m *= smoothstep(zr[0] - sz, zr[0] + sz, z) * smoothstep(zr[1] + sz, zr[1] - sz, z)
    return m


def make_head_frame() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal head-local basis (c_mid, right, up, fwd) measured on new bake."""
    yr, pr, rr = np.deg2rad(27.0), np.deg2rad(-8.0), np.deg2rad(-8.5)
    fwd = np.array([np.sin(yr) * np.cos(pr), np.sin(pr), np.cos(yr) * np.cos(pr)], dtype=np.float32)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    up /= np.linalg.norm(up)
    cr, sr = np.cos(rr), np.sin(rr)
    r2 = cr * right + sr * up
    u2 = -sr * right + cr * up
    orig = np.array([-0.0208, 0.8355, 0.0976], dtype=np.float32)
    c_mid = orig - 0.012 * u2  # origin used in head_local_grid.png (nose/cheek midplane)
    return c_mid, r2, u2, fwd


def main() -> None:
    t0 = time.perf_counter()
    data = load_baked(BAKED_DIR)
    pos = data["pos"]
    nrm = data["normal_low"]
    ao = data["ao"]
    rf = data["relief_fine"]
    rm = data["relief_med"]
    rc = data["relief_coarse"]
    n_high_raw = data["normal_high"]
    valid = data["valid"]

    H, W = valid.shape
    x = pos[..., 0]
    y = pos[..., 1]
    z = pos[..., 2]
    nx = nrm[..., 0]
    ny = nrm[..., 1]
    nz = nrm[..., 2]
    ax = np.abs(x)

    print(f"[paint v5] Loaded green_goblin baked buffers {H}x{W} (valid={valid.sum():,} px)")

    # -------------------------------------------------------------------------
    # 1. Healed, valid-masked smoothed normals/relief (ZERO gravelly speckle!)
    # -------------------------------------------------------------------------
    n_high_med = heal_and_smooth_normal(n_high_raw, valid, sigma=1.35, z_thresh=0.25)
    n_high_ultra = heal_and_smooth_normal(n_high_raw, valid, sigma=2.65, z_thresh=0.30)

    # Neutral flat tangent normal (used to stabilize glossy goggle lenses & glider panels)
    n_flat = np.empty((H, W, 3), dtype=np.float32)
    n_flat[..., 0] = 0.5
    n_flat[..., 1] = 0.5
    n_flat[..., 2] = 1.0

    rf_smooth = smooth_valid_scalar(rf, valid, sigma=1.45)
    rm_smooth = smooth_valid_scalar(rm, valid, sigma=0.95)
    ao_smooth = smooth_valid_scalar(ao, valid, sigma=1.0)

    # Clean curvature & relief masks without high-freq scan static spikes
    raised_f, recessed_f = cavity_mask(rf_smooth, rm_smooth, rc, gain=13500.0)
    raised_rib, recessed_rib = cavity_mask(rf_smooth * 0.08, rm_smooth, rc, gain=12000.0)
    raised_sharp, recessed_sharp = cavity_mask(rf, rm, None, gain=20000.0)
    curv_clean = curvature_from_normals(n_high_ultra, valid, radius=3)
    convex_clean = np.clip(curv_clean, 0.0, 1.0)
    concave_clean = np.clip(-curv_clean, 0.0, 1.0)

    edge_wear_clean = np.clip(0.45 * raised_rib + 0.65 * convex_clean, 0.0, 1.0)
    crevice_raw = np.clip(0.50 * recessed_f + 0.50 * concave_clean + 0.40 * (1.0 - ao_smooth), 0.0, 1.0)

    # Low/mid frequency procedural noises
    fbm_low = fbm_3d(pos, freq=14.0, octaves=3, seed=11, valid_mask=valid)
    fbm_mid = fbm_3d(pos, freq=38.0, octaves=2, seed=29, valid_mask=valid)
    fbm_pore = fbm_3d(pos, freq=240.0, octaves=2, seed=71, valid_mask=valid)
    wear_noise = np.clip(0.65 * fbm_low + 0.35 * fbm_mid, 0.0, 1.0)

    # Procedural 3D micro-textures (zero UV seams)
    cloth_h, cloth_n = cloth_weave(pos, nrm, freq=240.0, warp_ratio=0.52, strength=0.72, valid_mask=valid)
    leather_h, leather_n = leather_grain(pos, nrm, freq=130.0, seed=7, strength=0.68, valid_mask=valid)
    metal_h, metal_n = brushed_metal(pos, nrm, freq=220.0, stretch=14.0, axis=(0.2, 0.9, 0.4), seed=19, strength=0.28, valid_mask=valid)
    # Ultra-crisp royal-purple hex mesh on bat wings
    hex_h, hex_cell, hex_edge, hex_n = hex_mesh(
        pos, nrm, freq=128.0, line_width=0.14, bevel=0.048, strength=1.15, valid_mask=valid
    )
    # Fine tactical carbon-weave on undersuit
    suit_h, suit_cell, suit_edge, suit_n = hex_mesh(
        pos, nrm, freq=260.0, line_width=0.13, bevel=0.045, strength=0.58, valid_mask=valid
    )
    # Sleek directional brushed steel along glider blades & forearm blades
    blade_h, blade_n = brushed_metal(pos, nrm, freq=260.0, stretch=22.0, axis=(0.0, 0.0, 1.0), seed=31, strength=0.34, valid_mask=valid)
    # Ultra-silky subtle skin pore micro-normal (zero sandy grain!)
    pore_n = blend_layer(n_flat, leather_n, 0.015)

    # Initialize PBR arrays
    albedo = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.50, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    emissive = np.zeros((H, W, 3), dtype=np.float32)
    detail_n = n_flat.copy()
    base_n = n_high_med.copy()

    # Palette matched cleanly to /home/antigravity/upload/green-goblin.png
    c_emerald_dark = hex_to_rgb("#244119")
    c_emerald_mid = hex_to_rgb("#396326")
    c_emerald_lit = hex_to_rgb("#548535")
    c_undersuit = hex_to_rgb("#14171C")
    c_undersuit_hi = hex_to_rgb("#242932")
    c_bronze_wear = hex_to_rgb("#947448")
    c_gunmetal_wear = hex_to_rgb("#7A8390")

    c_purple_armor = hex_to_rgb("#3E2A5C")
    c_purple_armor_hi = hex_to_rgb("#5A3E82")
    c_purple_armor_dk = hex_to_rgb("#201433")

    # Richer royal plum hood matching reference (no muddy charcoal-brown!)
    c_hood_dark = hex_to_rgb("#2D1C40")
    c_hood_mid = hex_to_rgb("#482E62")
    c_hood_lit = hex_to_rgb("#62427D")
    c_hood_fray = hex_to_rgb("#72528C")
    c_hood_cave = hex_to_rgb("#1A1026")

    # Clean weathered Willem Dafoe skin palette (rich warm peach-tan, ZERO muddy brown!)
    c_skin_base = hex_to_rgb("#C09172")
    c_skin_lit = hex_to_rgb("#D5AD8E")
    c_skin_warm = hex_to_rgb("#B27C62")
    c_skin_contour = hex_to_rgb("#92624C")
    c_skin_crease = hex_to_rgb("#6E4536")
    c_lip_upper = hex_to_rgb("#A45D4E")
    c_lip_lower = hex_to_rgb("#C27664")
    c_mouth_cav = hex_to_rgb("#1A070A")
    c_teeth_ivory = hex_to_rgb("#F6F3EC")
    c_teeth_gap = hex_to_rgb("#9E9186")
    c_teeth_gum = hex_to_rgb("#985D54")
    c_goggle_lens_dk = hex_to_rgb("#0A0F15")
    c_goggle_lens_mid = hex_to_rgb("#182532")
    c_goggle_lens_hi = hex_to_rgb("#354F66")
    c_goggle_rim_dk = hex_to_rgb("#1C222A")
    c_goggle_rim_mid = hex_to_rgb("#36404D")
    c_goggle_rim_hi = hex_to_rgb("#637080")
    c_goggle_strap = hex_to_rgb("#1E222A")

    c_belt_tan = hex_to_rgb("#695235")
    c_belt_hi = hex_to_rgb("#896D48")
    c_belt_dk = hex_to_rgb("#3E2F1D")
    c_buckle = hex_to_rgb("#222730")
    c_bronze_trim = hex_to_rgb("#6E5436")
    c_bronze_hi = hex_to_rgb("#9C7D52")
    c_steel_blade = hex_to_rgb("#BCC5D2")
    c_steel_dk = hex_to_rgb("#58606B")
    c_gld_steel_hi = hex_to_rgb("#95A0B0")
    c_gld_steel_dk = hex_to_rgb("#48505C")

    c_pumpkin_shell = hex_to_rgb("#694124")
    c_pumpkin_orange = hex_to_rgb("#9A5B2C")
    c_pumpkin_glow = hex_to_rgb("#DEFF9E")

    c_glider_gun = hex_to_rgb("#282E37")
    c_glider_gun_hi = hex_to_rgb("#3A424E")
    c_glider_bronze = hex_to_rgb("#6A5134")
    c_glider_bronze_hi = hex_to_rgb("#8B6D47")
    c_glider_hex_cell = hex_to_rgb("#443074")
    c_glider_hex_line = hex_to_rgb("#110B1F")

    # =========================================================================
    # 2. BASE BODY: Battle-Damaged Metallic Olive-Emerald Armor + Dark Undersuit
    # =========================================================================
    em_var = np.clip(0.55 * fbm_low + 0.45 * fbm_mid, 0.0, 1.0)
    emerald_col = (
        c_emerald_dark[None, None, :] * (1.0 - em_var[..., None])
        + c_emerald_lit[None, None, :] * em_var[..., None]
    )
    emerald_col = blend_layer(emerald_col, c_emerald_mid, 0.35 * (1.0 - np.abs(em_var - 0.5) * 2.0))

    inner_thigh = (
        box_mask_3d(x, y, z, xr=(-0.095, 0.095), yr=(0.45, 0.59), zr=(-0.10, 0.08), sx=0.025, sy=0.028, sz=0.028)
        * smoothstep(0.08, 0.42, 1.0 - np.abs(nz))
    )
    back_facing = front_back_mask(nrm, "z", -1.0, 0.25, 0.22)
    # Organic vertical spine/pelvis seam following actual relief creases (zero horizontal stripes!)
    back_center_seam = (
        smoothstep(0.020, 0.006, np.abs(x))
        * smoothstep(0.49, 0.52, y)
        * smoothstep(0.61, 0.58, y)
        * smoothstep(-0.02, -0.06, z)
        * back_facing
        * smoothstep(0.48, 0.12, ao_smooth)
    )
    # Curved anatomical under-glute arc (follows natural glute cheek contour instead of straight box!)
    glute_arc_y = 0.522 + 0.36 * (np.abs(x) - 0.055) ** 2
    back_glute_fold = (
        smoothstep(0.011, 0.003, np.abs(y - glute_arc_y))
        * smoothstep(0.145, 0.110, np.abs(x))
        * smoothstep(-0.015, -0.055, z)
        * back_facing
        * (0.45 + 0.55 * smoothstep(0.62, 0.18, ao_smooth))
    )
    # Behind-knee flex crease (soft anatomical relief-gated)
    back_knee = (
        box_mask_3d(x, y, z, xr=(-0.21, 0.21), yr=(0.398, 0.456), zr=(-0.12, 0.02), sx=0.020, sy=0.016, sz=0.022)
        * back_facing
        * (0.35 + 0.65 * smoothstep(0.60, 0.18, ao_smooth))
    )
    # Soft armpit/rib flank undersuit (organic edge, zero sharp horizontal back cut!)
    flank_undersuit = (
        box_mask_3d(x, y, z, xr=(-0.118, 0.118), yr=(0.635, 0.720), zr=(-0.05, 0.05), sx=0.022, sy=0.028, sz=0.024)
        * smoothstep(0.38, 0.72, np.abs(nx))
    )

    undersuit_groove = np.clip(
        smoothstep(0.32, 0.72, recessed_f) * (0.72 + 0.28 * smoothstep(0.58, 0.15, ao_smooth))
        + 0.48 * smoothstep(0.26, 0.07, ao_smooth)
        + 0.68 * inner_thigh
        + 0.78 * np.clip(back_center_seam + back_glute_fold * 0.75, 0.0, 1.0)
        + 0.72 * back_knee
        + 0.46 * flank_undersuit,
        0.0,
        1.0,
    )
    undersuit_col = blend_layer(
        c_undersuit[None, None, :] * np.ones_like(albedo),
        c_undersuit_hi,
        suit_cell * 0.48,
    )

    body_col = blend_layer(emerald_col, undersuit_col, undersuit_groove * 0.92)
    body_rough = 0.36 + 0.07 * (1.0 - em_var) + 0.40 * undersuit_groove
    body_metal = 0.54 * (1.0 - undersuit_groove * 0.88)

    wear_mask_body = (
        smoothstep(0.36, 0.74, edge_wear_clean)
        * smoothstep(0.35, 0.68, wear_noise)
        * (1.0 - undersuit_groove * 0.85)
    )
    steel_chip = smoothstep(0.70, 0.90, edge_wear_clean * wear_noise * 1.38)
    body_col = blend_layer(body_col, c_bronze_wear, np.clip(wear_mask_body * 0.50, 0.0, 0.68))
    body_col = blend_layer(body_col, c_gunmetal_wear, steel_chip * 0.42)
    body_rough = body_rough * (1.0 - wear_mask_body * 0.16) + 0.30 * (wear_mask_body * 0.16)
    body_metal = np.clip(body_metal + 0.18 * wear_mask_body + 0.22 * steel_chip, 0.0, 0.84)
    body_col = blend_layer(body_col, hex_to_rgb("#10140E"), np.clip(crevice_raw * 0.44, 0.0, 0.52))

    albedo = body_col
    rough = body_rough
    metal = body_metal
    detail_n = np.where(undersuit_groove[..., None] > 0.45, suit_n, metal_n)
    base_n = blend_layer(base_n, n_high_ultra, 0.55)

    # =========================================================================
    # 3. MUTED ROYAL METALLIC PURPLE TACTICAL GUARDS & TIGHT CALF WRAPS
    # =========================================================================
    m_purp_l_shldr = (
        box_mask_3d(x, y, z, xr=(0.085, 0.165), yr=(0.685, 0.765), zr=(-0.095, 0.035), sx=0.010, sy=0.010, sz=0.014)
        * smoothstep(0.05, 0.42, nx + 0.35 * nz)
    )
    m_purp_l_fore = (
        box_mask_3d(x, y, z, xr=(0.115, 0.195), yr=(0.605, 0.705), zr=(-0.090, 0.005), sx=0.008, sy=0.008, sz=0.012)
        * smoothstep(-0.15, 0.28, nx - 0.15 * nz)
    )
    m_purp_l_thigh = (
        box_mask_3d(x, y, z, xr=(0.095, 0.175), yr=(0.455, 0.545), zr=(-0.030, 0.075), sx=0.010, sy=0.012, sz=0.014)
        * smoothstep(0.15, 0.52, nx + 0.25 * nz)
    )
    m_purp_r_thigh = (
        box_mask_3d(x, y, z, xr=(-0.185, -0.115), yr=(0.460, 0.540), zr=(-0.035, 0.065), sx=0.010, sy=0.012, sz=0.014)
        * smoothstep(0.20, 0.52, -nx + 0.15 * nz)
    )
    m_purp_calf_l = box_mask_3d(x, y, z, xr=(0.115, 0.215), yr=(0.328, 0.376), zr=(-0.095, 0.065), sx=0.006, sy=0.003, sz=0.010)
    m_purp_calf_r = box_mask_3d(x, y, z, xr=(-0.215, -0.115), yr=(0.330, 0.378), zr=(-0.095, 0.075), sx=0.006, sy=0.003, sz=0.010)
    m_purp_knee_l = box_mask_3d(x, y, z, xr=(0.115, 0.170), yr=(0.415, 0.460), zr=(0.015, 0.095), sx=0.008, sy=0.008, sz=0.010) * smoothstep(0.35, 0.72, raised_rib + 0.35 * convex_clean)
    m_purp_knee_r = box_mask_3d(x, y, z, xr=(-0.195, -0.135), yr=(0.435, 0.480), zr=(0.035, 0.115), sx=0.008, sy=0.008, sz=0.010) * smoothstep(0.35, 0.72, raised_rib + 0.35 * convex_clean)

    purple_guard_mask = np.clip(
        m_purp_l_shldr + m_purp_l_fore + m_purp_l_thigh + m_purp_r_thigh
        + m_purp_calf_l + m_purp_calf_r + m_purp_knee_l * 0.72 + m_purp_knee_r * 0.72,
        0.0, 1.0,
    ) * (1.0 - undersuit_groove * 0.65)

    p_col = blend_layer(c_purple_armor[None, None, :] * np.ones_like(albedo), c_purple_armor_hi, edge_wear_clean * 0.40)
    p_col = blend_layer(p_col, c_purple_armor_dk, recessed_f * 0.65 + (1.0 - ao_smooth) * 0.38)
    p_col = blend_layer(p_col, c_bronze_wear, smoothstep(0.50, 0.82, edge_wear_clean * wear_noise) * 0.38)
    calf_wrap_zone = np.clip(m_purp_calf_l + m_purp_calf_r, 0.0, 1.0)
    p_rough = np.where(calf_wrap_zone > 0.4, 0.86, 0.35 + 0.07 * (1.0 - fbm_mid))
    p_metal = np.where(calf_wrap_zone > 0.4, 0.04, 0.48)

    albedo = blend_layer(albedo, p_col, purple_guard_mask)
    rough = rough * (1.0 - purple_guard_mask) + p_rough * purple_guard_mask
    metal = metal * (1.0 - purple_guard_mask) + p_metal * purple_guard_mask
    detail_n = blend_layer(detail_n, np.where(calf_wrap_zone[..., None] > 0.4, cloth_n, metal_n), purple_guard_mask * 0.75)
    base_n = blend_layer(base_n, n_high_ultra, np.clip(m_purp_l_fore + m_purp_l_shldr, 0.0, 1.0) * 0.85)

    # Crisp dark gunmetal rim straps framing top & bottom of purple calf wraps
    m_calf_band_l = box_mask_3d(x, y, z, xr=(0.112, 0.218), zr=(-0.098, 0.068), sx=0.008, sz=0.012) * np.clip(
        smoothstep(0.0042, 0.0016, np.abs(y - 0.376)) + smoothstep(0.0042, 0.0016, np.abs(y - 0.328)), 0.0, 1.0
    )
    m_calf_band_r = box_mask_3d(x, y, z, xr=(-0.218, -0.112), zr=(-0.098, 0.078), sx=0.008, sz=0.012) * np.clip(
        smoothstep(0.0042, 0.0016, np.abs(y - 0.378)) + smoothstep(0.0042, 0.0016, np.abs(y - 0.330)), 0.0, 1.0
    )
    m_calf_bands = np.clip(m_calf_band_l + m_calf_band_r, 0.0, 1.0)
    albedo = blend_layer(albedo, c_glider_gun, m_calf_bands * 0.94)
    rough = rough * (1.0 - m_calf_bands) + 0.32 * m_calf_bands
    metal = metal * (1.0 - m_calf_bands) + 0.76 * m_calf_bands

    # Battle-damaged gunmetal shoulder ring on left shoulder
    l_shldr_tear = smoothstep(0.032, 0.022, np.sqrt((z + 0.015) ** 2 + (y - 0.728) ** 2)) * box_mask_3d(x, y, z, xr=(0.095, 0.140), sx=0.01)
    l_shldr_ring = smoothstep(0.036, 0.031, np.abs(np.sqrt((z + 0.015) ** 2 + (y - 0.728) ** 2) - 0.026)) * l_shldr_tear
    albedo = blend_layer(albedo, hex_to_rgb("#545B66"), l_shldr_ring * 0.76)
    metal = np.clip(metal + 0.34 * l_shldr_ring, 0.0, 0.94)
    rough = rough * (1.0 - l_shldr_ring * 0.5) + 0.26 * (l_shldr_ring * 0.5)

    # =========================================================================
    # 4. UTILITY BELT, DIAGONAL STRAPS (+ contact shadow) & HIP SATCHEL POUCH
    # =========================================================================
    belt_y_c = 0.625 + 0.004 * np.sin((x + 0.02) * 8.0) - 0.008 * np.clip(-z, 0.0, 0.10) * 6.0
    m_belt = (
        smoothstep(0.024, 0.020, np.abs(y - belt_y_c))
        * box_mask_3d(x, y, z, xr=(-0.115, 0.115), zr=(-0.105, 0.085), sx=0.010, sy=0.004, sz=0.012)
    )
    m_satchel = (
        box_mask_3d(x, y, z, xr=(0.088, 0.160), yr=(0.582, 0.662), zr=(-0.082, 0.012), sx=0.008, sy=0.008, sz=0.010)
        * smoothstep(0.05, 0.30, nx - 0.15 * y + 0.25)
    )
    d_strap_front = np.abs((y - 0.625) + 0.62 * (x - 0.055))
    m_strap_f = smoothstep(0.0125, 0.0090, d_strap_front) * box_mask_3d(x, y, z, xr=(-0.085, 0.085), yr=(0.615, 0.730), zr=(0.005, 0.085)) * front_back_mask(nrm, "z", 1.0, 0.15, 0.25)
    d_strap_back = np.abs((y - 0.635) - 0.95 * (x + 0.045))
    strap_b_box = box_mask_3d(x, y, z, xr=(-0.092, 0.092), yr=(0.625, 0.768), zr=(-0.110, -0.020), sx=0.008, sy=0.008) * front_back_mask(nrm, "z", -1.0, 0.18, 0.22)
    m_strap_b = smoothstep(0.0125, 0.0095, d_strap_back) * strap_b_box
    m_strap_b_shadow = smoothstep(0.0185, 0.0120, d_strap_back) * strap_b_box * (1.0 - m_strap_b)

    m_belt_shadow = (
        smoothstep(0.030, 0.023, np.abs(y - belt_y_c))
        * box_mask_3d(x, y, z, xr=(-0.118, 0.118), zr=(-0.108, 0.088))
        * (1.0 - m_belt)
    )
    albedo = blend_layer(albedo, hex_to_rgb("#0F120D"), np.clip(m_strap_b_shadow * 0.72 + m_belt_shadow * 0.45, 0.0, 0.78))

    tan_mask = np.clip(m_belt + m_satchel + m_strap_f * 0.88 + m_strap_b * 0.96, 0.0, 1.0)
    tan_var = np.clip(0.5 * fbm_mid + 0.5 * leather_h, 0.0, 1.0)
    tan_col = blend_layer(c_belt_dk[None, None, :] * np.ones_like(albedo), c_belt_tan, smoothstep(0.15, 0.65, ao_smooth))
    tan_col = blend_layer(tan_col, c_belt_hi, np.clip(tan_var * 0.40 + raised_rib * 0.30 + convex_clean * 0.18, 0.0, 0.54))
    tan_col = blend_layer(tan_col, hex_to_rgb("#261D12"), recessed_f * 0.62)
    tan_col = blend_layer(tan_col, hex_to_rgb("#46331F"), m_strap_b * 0.28)

    albedo = blend_layer(albedo, tan_col, tan_mask)
    rough = rough * (1.0 - tan_mask) + (0.76 + 0.10 * (1.0 - tan_var)) * tan_mask
    metal = metal * (1.0 - tan_mask) + 0.04 * tan_mask
    detail_n = blend_layer(detail_n, leather_n, tan_mask * 0.82)

    # Dark gunmetal central X-belt buckle
    m_buckle = (
        box_mask_3d(x, y, z, xr=(-0.039, 0.009), yr=(0.610, 0.644), zr=(0.025, 0.095), sx=0.004, sy=0.004, sz=0.008)
        * front_back_mask(nrm, "z", 1.0, 0.20, 0.22)
    )
    buck_col = blend_layer(c_buckle[None, None, :] * np.ones_like(albedo), c_gunmetal_wear * 0.78, edge_wear_clean * 0.48)
    albedo = blend_layer(albedo, buck_col, m_buckle)
    rough = rough * (1.0 - m_buckle) + 0.24 * m_buckle
    metal = metal * (1.0 - m_buckle) + 0.90 * m_buckle
    detail_n = blend_layer(detail_n, metal_n, m_buckle)

    m_belt_fast = tan_mask * smoothstep(0.70, 0.92, raised_sharp) * (1.0 - m_buckle)
    albedo = blend_layer(albedo, c_bronze_hi, m_belt_fast * 0.70)
    metal = metal * (1.0 - m_belt_fast * 0.78) + 0.86 * (m_belt_fast * 0.78)
    rough = rough * (1.0 - m_belt_fast * 0.65) + 0.26 * (m_belt_fast * 0.65)

    # =========================================================================
    # 5. LEFT & RIGHT FOREARM STEEL BLADES & BRONZE MOUNTING SLEEVES
    # =========================================================================
    l_blade_line = 0.148 + (0.715 - y) * 0.56
    m_l_blades = (
        smoothstep(l_blade_line - 0.012, l_blade_line - 0.002, x)
        * box_mask_3d(x, y, z, yr=(0.592, 0.735), zr=(-0.095, -0.012), sx=0.005, sy=0.006, sz=0.008)
    )
    m_r_blades = (
        box_mask_3d(x, y, z, xr=(-0.228, -0.140), yr=(0.618, 0.695), zr=(-0.125, -0.065), sx=0.006, sy=0.006, sz=0.006)
        * smoothstep(0.25, 0.75, -nz - 0.35 * nx)
        * smoothstep(0.18, 0.60, raised_f + 0.45 * (1.0 - recessed_f))
    )
    blade_mask = np.clip(m_l_blades + m_r_blades, 0.0, 1.0)
    m_blade_mount = (
        blade_mask
        * (
            box_mask_3d(x, y, z, yr=(0.672, 0.708), sy=0.005) * (x > 0.12).astype(np.float32)
            + box_mask_3d(x, y, z, xr=(-0.178, -0.145), yr=(0.655, 0.688), sx=0.005, sy=0.005)
        )
        * smoothstep(0.25, 0.65, raised_rib + 0.35)
    )
    m_blade_mount = np.clip(m_blade_mount, 0.0, 1.0)

    steel_col = blend_layer(c_steel_dk[None, None, :] * np.ones_like(albedo), c_steel_blade, np.clip(0.55 + 0.35 * edge_wear_clean + 0.15 * blade_h, 0.0, 1.0))
    steel_col = blend_layer(steel_col, hex_to_rgb("#262B33"), recessed_sharp * 0.50)
    steel_col = blend_layer(steel_col, c_bronze_hi, m_blade_mount * 0.90)
    albedo = blend_layer(albedo, steel_col, blade_mask)
    rough = rough * (1.0 - blade_mask) + (0.17 + 0.12 * m_blade_mount) * blade_mask
    metal = metal * (1.0 - blade_mask) + (0.94 - 0.10 * m_blade_mount) * blade_mask
    detail_n = blend_layer(detail_n, blade_n, blade_mask * 0.78)
    base_n = blend_layer(base_n, n_high_ultra, blade_mask * 0.85)

    # =========================================================================
    # 6. BOOTS & INSTEP STRAPS
    # =========================================================================
    m_boot_l = box_mask_3d(x, y, z, xr=(0.116, 0.214), yr=(0.275, 0.328), zr=(-0.092, 0.095), sx=0.008, sy=0.004, sz=0.010)
    m_boot_r = box_mask_3d(x, y, z, xr=(-0.198, -0.108), yr=(0.275, 0.330), zr=(-0.095, 0.115), sx=0.008, sy=0.004, sz=0.010)
    m_boots = np.clip(m_boot_l + m_boot_r, 0.0, 1.0)
    m_boot_sole = m_boots * smoothstep(0.289, 0.277, y)
    m_boot_strap = m_boots * smoothstep(0.34, 0.72, recessed_f + 0.45 * (1.0 - ao_smooth))
    m_boot_trim = np.clip(m_boot_sole + m_boot_strap * 0.78, 0.0, 1.0)
    boot_trim_col = blend_layer(c_glider_gun[None, None, :] * np.ones_like(albedo), c_bronze_trim, edge_wear_clean * 0.45)
    albedo = blend_layer(albedo, boot_trim_col, m_boot_trim)
    rough = rough * (1.0 - m_boot_trim) + 0.30 * m_boot_trim
    metal = metal * (1.0 - m_boot_trim) + 0.82 * m_boot_trim

    # =========================================================================
    # 7. HEAD-LOCAL COORDINATES (u, v, w in mm) — LOCKED TO lowpoly_uv.glb
    # =========================================================================
    c_mid, h_right, h_up, h_fwd = make_head_frame()
    dx_h = x - c_mid[0]
    dy_h = y - c_mid[1]
    dz_h = z - c_mid[2]
    hu = (dx_h * h_right[0] + dy_h * h_right[1] + dz_h * h_right[2]) * 1000.0  # mm
    hv = (dx_h * h_up[0] + dy_h * h_up[1] + dz_h * h_up[2]) * 1000.0        # mm
    hw = (dx_h * h_fwd[0] + dy_h * h_fwd[1] + dz_h * h_fwd[2]) * 1000.0     # mm
    hnw = nx * h_fwd[0] + ny * h_fwd[1] + nz * h_fwd[2]
    hnu = nx * h_right[0] + ny * h_right[1] + nz * h_right[2]
    hnv = nx * h_up[0] + ny * h_up[1] + nz * h_up[2]

    # Exact sculpted face-opening inside hood brim (v7: smooth jaw feather, lowered roof_v)
    u_face_c = -1.5 + 0.04 * hv
    v_face_c = -1.5
    ru_open = np.where(
        hv > 12.0,
        33.5 - 0.14 * (hv - 12.0) - 0.008 * np.maximum(hv - 20.0, 0.0) ** 2,
        np.where(
            hv > -12.0,
            np.where(hu < u_face_c, 35.0, 33.4),
            np.where(hu < u_face_c, 35.0 - 0.58 * (-12.0 - hv), 33.4 - 0.56 * (-12.0 - hv)),
        ),
    )
    roof_v = 28.4 - 0.0155 * (hu - 1.5) ** 2
    chin_v = -36.8 + 0.022 * (hu + 1.0) ** 2
    in_head_vol = (
        smoothstep(-19.0, -11.5, hw)
        * smoothstep(-0.40, -0.02, hnw)
        * box_mask_3d(x, y, z, xr=(-0.078, 0.028), yr=(0.768, 0.875), zr=(0.048, 0.125), sx=0.005, sy=0.005, sz=0.005)
    )
    side_open = smoothstep(ru_open + 1.8, ru_open - 1.8, np.abs(hu - u_face_c))
    side_open *= smoothstep(34.5, 30.8, hu - 0.10 * np.maximum(hv, 0.0))
    not_brim_ceiling = 1.0 - smoothstep(21.0, 25.5, hv) * smoothstep(-0.02, -0.22, hnv)
    roof_open = smoothstep(roof_v + 1.4, roof_v - 1.4, hv) * not_brim_ceiling
    chin_open = smoothstep(chin_v - 2.6, chin_v + 1.8, hv)
    not_hood_cave = 1.0 - smoothstep(0.24, 0.06, ao_smooth) * smoothstep(-7.5, -14.0, hw) * smoothstep(24.0, 31.0, np.abs(hu))

    m_face = in_head_vol * side_open * roof_open * chin_open * not_hood_cave
    m_face = smoothstep(0.26, 0.72, m_face)

    # =========================================================================
    # 8. TATTERED ROYAL PLUM-PURPLE HOOD & DRAPED NECK SCARF
    # =========================================================================
    front_scarf_ymin = 0.672 + 1.85 * np.minimum(np.abs(x + 0.032), 0.16) ** 1.35
    # Scalloped tattered back hood hem (zero straight horizontal cut across back!)
    back_scarf_ymin = (
        0.728 + 0.12 * x + 0.90 * np.maximum(np.abs(x + 0.01) - 0.09, 0.0) ** 1.2
        + 0.008 * np.sin(x * 46.0 + 0.4) + 0.006 * (fbm_mid - 0.5)
    )
    tb = smoothstep(-0.045, -0.005, z)
    scarf_ymin = tb * front_scarf_ymin + (1.0 - tb) * back_scarf_ymin

    scarf_xmax = 0.145 + 0.025 * smoothstep(0.73, 0.77, y)
    scarf_xmin = -0.152 - 0.056 * smoothstep(0.715, 0.738, y)
    m_hood_scarf = (
        smoothstep(scarf_ymin - 0.008, scarf_ymin + 0.008, y)
        * smoothstep(scarf_xmin - 0.008, scarf_xmin + 0.008, x)
        * smoothstep(scarf_xmax + 0.008, scarf_xmax - 0.008, x)
        * smoothstep(-0.148, -0.126, z)
    )
    m_scarf_flap_r = box_mask_3d(x, y, z, xr=(-0.205, -0.125), yr=(0.724, 0.782), zr=(-0.118, 0.048), sx=0.005, sy=0.004, sz=0.008)
    m_hood_scarf = np.maximum(m_hood_scarf, m_scarf_flap_r)
    m_hood_scarf = np.maximum(m_hood_scarf, smoothstep(0.784, 0.794, y) * box_mask_3d(x, y, z, xr=(-0.135, 0.065), sx=0.015))
    m_hood_scarf *= 1.0 - smoothstep(0.676, 0.665, y) * (z > 0.02).astype(np.float32)
    m_hood_only = m_hood_scarf * (1.0 - m_face)

    hood_var = np.clip(0.55 * fbm_low + 0.45 * fbm_mid, 0.0, 1.0)
    hood_col = blend_layer(c_hood_dark[None, None, :] * np.ones_like(albedo), c_hood_mid, np.clip(0.38 + 0.62 * hood_var, 0.0, 1.0))
    fold_hi = np.clip(0.50 * raised_f + 0.55 * convex_clean, 0.0, 1.0)
    hood_col = blend_layer(hood_col, c_hood_lit, fold_hi * 0.48)
    near_hem = smoothstep(0.022, 0.0, np.abs(y - scarf_ymin)) * m_hood_only
    hood_col = blend_layer(hood_col, c_hood_fray, near_hem * 0.36 * wear_noise)

    back_hem_ao = smoothstep(0.036, 0.002, np.abs(y - back_scarf_ymin)) * (1.0 - tb) * m_hood_only
    back_hood_tail = box_mask_3d(x, y, z, xr=(-0.09, 0.07), yr=(0.74, 0.80), zr=(-0.14, -0.04)) * smoothstep(0.55, 0.15, ao_smooth)
    brim_inner_band = (
        in_head_vol
        * smoothstep(ru_open + 7.5, ru_open - 0.5, np.abs(hu - u_face_c))
        * smoothstep(roof_v + 8.5, roof_v - 1.0, hv)
        * smoothstep(chin_v - 7.5, chin_v + 2.5, hv)
        * (1.0 - m_face)
    )
    # Extra deep dark under-chin cast shadow on neck scarf so ZERO bright purple strip touches chin!
    under_chin_cast = (
        in_head_vol
        * smoothstep(chin_v + 2.5, chin_v - 5.5, hv)
        * smoothstep(18.0, 8.0, np.abs(hu - 0.5))
    )
    hood_shadow = np.clip(
        recessed_f * 0.68 + (1.0 - ao_smooth) * 0.56 + 0.32 * back_hem_ao + 0.36 * back_hood_tail + 0.82 * brim_inner_band + 0.65 * under_chin_cast,
        0.0,
        0.95,
    )
    hood_col = blend_layer(hood_col, hex_to_rgb("#140B1C"), hood_shadow)

    albedo = blend_layer(albedo, hood_col, m_hood_only)
    rough = rough * (1.0 - m_hood_only) + (0.88 + 0.05 * (1.0 - hood_var)) * m_hood_only
    metal = metal * (1.0 - m_hood_only) + 0.0 * m_hood_only
    detail_n = blend_layer(detail_n, cloth_n, m_hood_only * 0.92)
    base_n = blend_layer(base_n, n_high_med, m_hood_only * 0.85)

    # =========================================================================
    # 9. CLEAN WILLEM DAFOE FACE, EXPRESSIVE CONTOURS, LIPS & GLEAMING TEETH
    # =========================================================================
    skin_var = np.clip(0.55 * fbm_mid + 0.45 * fbm_pore, 0.0, 1.0)
    skin_col = blend_layer(
        c_skin_base[None, None, :] * np.ones_like(albedo),
        c_skin_warm,
        skin_var * 0.16,
    )

    hl_cheek_l = np.exp(-(((hu + 21.0) / 8.5) ** 2 + ((hv + 7.0) / 7.5) ** 2))
    hl_cheek_r = np.exp(-(((hu - 18.5) / 8.0) ** 2 + ((hv + 4.0) / 7.0) ** 2))
    hl_nose = np.exp(-(((hu + 0.5) / 3.8) ** 2 + ((hv - 0.0) / 8.5) ** 2))
    hl_chin = np.exp(-(((hu + 0.5) / 7.5) ** 2 + ((hv + 30.5) / 5.5) ** 2))
    hl_fore = np.exp(-(((hu + 0.5) / 13.0) ** 2 + ((hv - 22.0) / 5.0) ** 2))
    skin_hi = np.clip(0.58 * (hl_cheek_l + hl_cheek_r) + 0.62 * hl_nose + 0.55 * hl_chin + 0.25 * hl_fore, 0.0, 1.0)
    skin_col = blend_layer(skin_col, c_skin_lit, skin_hi * 0.50)

    blush = np.exp(-(((hu + 0.8) / 5.2) ** 2 + ((hv + 2.0) / 4.2) ** 2)) * 0.50 + (hl_cheek_l + hl_cheek_r) * 0.28
    skin_col = blend_layer(skin_col, hex_to_rgb("#C87C68"), np.clip(blush * 0.20, 0.0, 0.22))

    cheek_hol_l = np.exp(-(((hu + 25.5) / 7.0) ** 2 + ((hv + 17.5) / 9.0) ** 2))
    cheek_hol_r = np.exp(-(((hu - 23.5) / 6.5) ** 2 + ((hv + 13.5) / 8.5) ** 2))
    jaw_shade = smoothstep(chin_v + 9.5, chin_v + 0.5, hv) * 0.72
    brim_shadow_u = smoothstep(ru_open - 9.5, ru_open - 0.5, np.abs(hu - u_face_c)) * 0.54
    brim_shadow_top = smoothstep(roof_v - 9.5, roof_v - 0.5, hv) * 0.72
    contour = np.clip(
        0.36 * (cheek_hol_l + cheek_hol_r)
        + 0.30 * smoothstep(0.66, 0.14, ao_smooth)
        + 0.20 * concave_clean
        + jaw_shade
        + brim_shadow_u
        + brim_shadow_top,
        0.0,
        0.80,
    )
    skin_col = blend_layer(skin_col, c_skin_contour, contour * 0.56)

    rim_cast = np.clip(
        smoothstep(roof_v - 4.0, roof_v + 0.5, hv) * 0.68
        + smoothstep(ru_open - 4.2, ru_open + 0.5, np.abs(hu - u_face_c)) * 0.54
        + smoothstep(chin_v + 5.8, chin_v - 1.2, hv) * 0.85,
        0.0,
        0.88,
    )
    skin_col = blend_layer(skin_col, hex_to_rgb("#241418"), rim_cast * 0.70)

    # Expressive symmetric Willem Dafoe laugh folds framing the wide centered grin
    v_nl_l = -4.0 - 1.55 * (-9.5 - hu)
    m_nl_l = (
        smoothstep(2.4, 0.5, np.abs(hv - v_nl_l))
        * smoothstep(-21.5, -17.0, hu)
        * smoothstep(-8.0, -11.0, hu)
    )
    v_nl_r = -1.5 - 1.15 * (hu - 7.5)
    m_nl_r = (
        smoothstep(2.4, 0.5, np.abs(hv - v_nl_r))
        * smoothstep(6.5, 9.5, hu)
        * smoothstep(22.0, 18.0, hu)
    )
    under_nose = smoothstep(-0.14, -0.52, hnv)
    nostril_l = np.exp(-(((hu + 5.6) / 2.2) ** 2 + ((hv + 4.4) / 1.8) ** 2)) * under_nose
    nostril_r = np.exp(-(((hu - 4.1) / 2.2) ** 2 + ((hv + 6.1) / 1.8) ** 2)) * under_nose
    philtrum = np.exp(-(((hu + 1.0) / 1.8) ** 2 + ((hv + 12.2) / 2.8) ** 2)) * 0.34
    frown = np.exp(-(((hu + 0.5) / 4.8) ** 2 + ((hv - 19.2) / 4.5) ** 2)) * 0.50
    v_chin_fold = -25.2 + 0.22 * (hu - 1.0) + 0.011 * (hu - 1.0) ** 2
    m_chin_fold = smoothstep(2.0, 0.5, np.abs(hv - v_chin_fold)) * smoothstep(9.5, 3.0, np.abs(hu - 1.0)) * 0.55

    fine_creases = np.clip(0.74 * (m_nl_l + m_nl_r) + philtrum + frown + m_chin_fold, 0.0, 0.82)
    skin_col = blend_layer(skin_col, c_skin_crease, fine_creases * 0.68)
    skin_col = blend_layer(skin_col, hex_to_rgb("#3A1D19"), np.clip(nostril_l + nostril_r, 0.0, 1.0) * 0.85)

    # --- v11 CLEAN GLEAMING IVORY GRIN (exact v10 coords, ZERO zipper/stitch dots!) ---
    du_m = hu - 1.6
    v_smile = -19.5 + 0.244 * du_m + 0.0091 * du_m ** 2
    corner_t = np.clip(1.0 - (du_m / 15.2) ** 2, 0.0, 1.0)
    cav_hh_top = 3.05 * np.power(corner_t, 0.48)
    cav_hh_bot = 3.00 * np.power(corner_t, 0.52)
    in_mouth_x = smoothstep(15.4, 14.4, np.abs(du_m))

    # Stronger crisp rosy-terracotta upper & lower lip borders framing opening cleanly
    dv_m = hv - v_smile
    d_up_lip = dv_m - cav_hh_top
    m_up_lip = (
        smoothstep(-0.30, 0.22, d_up_lip)
        * smoothstep(2.55, 0.65, d_up_lip)
        * smoothstep(16.0, 13.0, np.abs(du_m))
    )
    d_lo_lip = (-cav_hh_bot) - dv_m
    m_lo_lip = (
        smoothstep(-0.30, 0.22, d_lo_lip)
        * smoothstep(3.30, 0.85, d_lo_lip)
        * smoothstep(14.8, 11.2, np.abs(du_m))
    )
    skin_col = blend_layer(skin_col, hex_to_rgb("#9E5749"), m_up_lip * 0.86)
    skin_col = blend_layer(skin_col, hex_to_rgb("#B86B5B"), m_lo_lip * 0.84)
    lo_lip_hi = m_lo_lip * np.exp(-((du_m / 6.2) ** 2)) * smoothstep(2.0, 0.7, np.abs(d_lo_lip - 1.3))
    skin_col = blend_layer(skin_col, hex_to_rgb("#DCA390"), lo_lip_hi * 0.52)

    # Clean continuous recessed dark burgundy-black mouth cavity shadow
    m_cav = (
        smoothstep(cav_hh_top + 0.14, cav_hh_top - 0.16, dv_m)
        * smoothstep(-cav_hh_bot - 0.14, -cav_hh_bot + 0.16, dv_m)
        * in_mouth_x
    )
    skin_col = blend_layer(skin_col, hex_to_rgb("#180609"), m_cav * 0.97)

    # Dominant solid gleaming ivory UPPER teeth arch (~4.0 mm tall, ZERO dotted lower row!)
    upper_top = cav_hh_top - 0.16
    upper_bot = -0.95 * np.power(corner_t, 0.46)
    m_teeth = (
        smoothstep(upper_top + 0.14, upper_top - 0.14, dv_m)
        * smoothstep(upper_bot - 0.14, upper_bot + 0.14, dv_m)
        * smoothstep(13.6, 12.6, np.abs(du_m))
        * m_cav
    )

    # Hair-thin warm-ivory vertical enamel creases (~15-20% soft subtle dividers, NO dark dots!)
    u_tooth_coord = np.arcsin(np.clip(du_m / 16.0, -0.99, 0.99)) * (16.0 / np.pi) * 1.10
    tooth_edge = np.abs(np.cos(u_tooth_coord * np.pi / 1.92))
    tooth_gap = smoothstep(0.065, 0.008, tooth_edge) * smoothstep(upper_bot + 0.15, upper_bot + 0.95, dv_m)
    gum_fade = smoothstep(upper_top - 0.65, upper_top + 0.05, dv_m)
    corner_fade = smoothstep(7.8, 13.6, np.abs(du_m))

    teeth_col = blend_layer(hex_to_rgb("#F6F3EB")[None, None, :] * np.ones_like(albedo), hex_to_rgb("#CEC6BA"), tooth_gap * 0.24)
    teeth_col = blend_layer(teeth_col, hex_to_rgb("#B89E94"), gum_fade * 0.20)
    teeth_col = blend_layer(teeth_col, hex_to_rgb("#A89D93"), corner_fade * 0.34)
    skin_col = blend_layer(skin_col, teeth_col, m_teeth)

    albedo = blend_layer(albedo, skin_col, m_face)
    skin_rough = 0.49 + 0.05 * (1.0 - skin_var) - 0.04 * skin_hi
    skin_rough = skin_rough * (1.0 - m_up_lip * 0.32 - m_lo_lip * 0.36) + 0.34 * (m_up_lip * 0.32 + m_lo_lip * 0.36)
    skin_rough = skin_rough * (1.0 - m_cav) + 0.82 * m_cav
    skin_rough = skin_rough * (1.0 - m_teeth) + 0.20 * m_teeth
    rough = rough * (1.0 - m_face) + skin_rough * m_face
    metal = metal * (1.0 - m_face) + 0.0 * m_face
    detail_n = blend_layer(detail_n, np.where(m_teeth[..., None] > 0.4, n_flat, pore_n), m_face)
    # Silky smooth nose/cheek normals (kills sandy chatter!)
    base_n = blend_layer(base_n, n_high_ultra, m_face * 0.85)
    base_n = blend_layer(base_n, n_flat, m_face * 0.28)
    base_n = blend_layer(base_n, n_flat, m_teeth * 0.78)

    # =========================================================================
    # 10. RAZOR-SHARP DARK AVIATOR GOGGLES (v10 exact 0.0mm verified fit + anodized rims!)
    # =========================================================================
    d_gl = np.hypot((hu + 18.3) / 10.5, (hv - 7.2) / 9.5)
    d_gr = np.hypot((hu - 13.2) / 9.6, (hv - 12.5) / 9.3)
    g_lens_zone = (
        smoothstep(-10.5, -4.5, hw)
        * smoothstep(-0.20, 0.15, hnw)
        * box_mask_3d(x, y, z, xr=(-0.078, 0.026), yr=(0.798, 0.868), zr=(0.058, 0.128), sx=0.004, sy=0.004, sz=0.004)
    )
    g_rim_zone = (
        smoothstep(-14.5, -7.5, hw)
        * box_mask_3d(x, y, z, xr=(-0.080, 0.028), yr=(0.796, 0.870), zr=(0.056, 0.130), sx=0.004, sy=0.004, sz=0.004)
    )

    m_lens_l = smoothstep(1.005, 0.960, d_gl) * g_lens_zone
    m_lens_r = smoothstep(1.005, 0.960, d_gr) * g_lens_zone
    m_lens = np.clip(m_lens_l + m_lens_r, 0.0, 1.0)

    # Crisp full-cup gunmetal rims (0.97..1.32/1.30 hugs 100% of sculpted barrel, ZERO skin on rim!)
    m_rim_l = smoothstep(1.34, 1.28, d_gl) * smoothstep(0.965, 1.005, d_gl) * g_rim_zone * (1.0 - m_lens)
    m_rim_r = smoothstep(1.32, 1.26, d_gr) * smoothstep(0.965, 1.005, d_gr) * g_rim_zone * (1.0 - m_lens)

    v_bridge = 10.6 + 0.165 * hu
    m_bridge = (
        smoothstep(2.45, 1.75, np.abs(hv - v_bridge))
        * smoothstep(7.4, 5.4, np.abs(hu + 2.2))
        * smoothstep(-4.0, 0.5, hw)
        * g_rim_zone
        * (1.0 - m_lens)
    )
    m_rim_all = np.clip(m_rim_l + m_rim_r + m_bridge, 0.0, 1.0)

    m_strap_l = (
        smoothstep(3.4, 2.0, np.abs(hv - 8.6))
        * smoothstep(-28.0, -30.0, hu)
        * smoothstep(-44.0, -36.0, hu)
        * smoothstep(-22.0, -10.0, hw)
        * box_mask_3d(x, y, z, yr=(0.810, 0.858), zr=(0.062, 0.120), sx=0.004, sy=0.004, sz=0.004)
        * (1.0 - m_hood_only)
    )
    m_strap_r = (
        smoothstep(3.4, 2.0, np.abs(hv - 13.8))
        * smoothstep(23.0, 25.0, hu)
        * smoothstep(40.0, 32.0, hu)
        * smoothstep(-22.0, -10.0, hw)
        * box_mask_3d(x, y, z, yr=(0.814, 0.862), zr=(0.052, 0.106), sx=0.004, sy=0.004, sz=0.004)
        * (1.0 - m_hood_only)
    )
    m_goggle_strap = np.clip(m_strap_l + m_strap_r, 0.0, 1.0) * (1.0 - m_rim_all) * (1.0 - m_lens)

    # Clean cool dark AO contact shadow strictly underneath lower outer rims against cheek
    m_rim_ao = (
        np.clip(
            smoothstep(1.48, 1.32, d_gl) * smoothstep(1.25, 1.33, d_gl)
            + smoothstep(1.46, 1.30, d_gr) * smoothstep(1.23, 1.31, d_gr),
            0.0,
            1.0,
        )
        * g_rim_zone
        * m_face
        * (1.0 - m_rim_all)
        * (1.0 - m_lens)
    )
    albedo = blend_layer(albedo, hex_to_rgb("#241C24"), m_rim_ao * 0.58)

    lens_u = np.where(d_gl < d_gr, (hu + 18.3) / 10.5, (hu - 13.2) / 9.6)
    lens_v = np.where(d_gl < d_gr, (hv - 7.2) / 9.5, (hv - 12.5) / 9.3)
    lens_sky = np.clip(0.55 * lens_v - 0.35 * lens_u + 0.32, 0.0, 1.0)
    lens_spec_band = np.exp(-(((lens_v - 0.38 + 0.32 * lens_u) / 0.28) ** 2)) * 0.42
    lens_col = blend_layer(c_goggle_lens_dk[None, None, :] * np.ones_like(albedo), c_goggle_lens_mid, lens_sky * 0.72)
    lens_col = blend_layer(lens_col, c_goggle_lens_hi, lens_spec_band * 0.52)
    lens_edge = smoothstep(0.78, 0.99, np.minimum(d_gl, d_gr))
    lens_col = blend_layer(lens_col, hex_to_rgb("#04070B"), lens_edge * 0.70)

    albedo = blend_layer(albedo, lens_col, m_lens)
    rough = rough * (1.0 - m_lens) + 0.08 * m_lens
    metal = metal * (1.0 - m_lens) + 0.16 * m_lens
    detail_n = blend_layer(detail_n, n_flat, m_lens)
    # 97% flat tangent normal on glass lenses -> zero crumpled reflections!
    base_n = blend_layer(base_n, n_flat, m_lens * 0.97)

    rim_ring_d = np.minimum(np.abs(d_gl - 1.14), np.abs(d_gr - 1.14))
    rim_bevel_hi = np.clip(smoothstep(0.11, 0.02, rim_ring_d) * (0.55 + 0.45 * np.clip(hnv + 0.25, 0.0, 1.0)), 0.0, 1.0)
    rim_col = blend_layer(c_goggle_rim_dk[None, None, :] * np.ones_like(albedo), c_goggle_rim_mid, 0.45 + 0.55 * rim_bevel_hi)
    rim_col = blend_layer(rim_col, c_goggle_rim_hi, rim_bevel_hi * 0.30)
    albedo = blend_layer(albedo, rim_col, m_rim_all)
    # Anodized dark slate gunmetal (metal=0.32, rough=0.31) kills warm rusty cheek reflection completely!
    rough = rough * (1.0 - m_rim_all) + 0.31 * m_rim_all
    metal = metal * (1.0 - m_rim_all) + 0.32 * m_rim_all
    detail_n = blend_layer(detail_n, n_flat, m_rim_all)
    base_n = blend_layer(base_n, n_flat, m_rim_all * 0.94)

    albedo = blend_layer(albedo, c_goggle_strap, m_goggle_strap * 0.96)
    rough = rough * (1.0 - m_goggle_strap) + 0.48 * m_goggle_strap
    metal = metal * (1.0 - m_goggle_strap) + 0.20 * m_goggle_strap
    base_n = blend_layer(base_n, n_flat, m_goggle_strap * 0.72)

    # =========================================================================
    # 11. RIGHT-HAND PUMPKIN BOMB (Re-centered on NEW bake: -0.2235, 0.6178!)
    # =========================================================================
    d_pb_xy = np.hypot(x - (-0.2235), y - 0.6178)
    m_pb_shell = (
        smoothstep(0.0195, 0.0152, d_pb_xy)
        * box_mask_3d(x, y, z, zr=(-0.050, -0.010), sz=0.005)
        * smoothstep(-0.15, 0.25, nz)
    )
    pb_col = blend_layer(c_pumpkin_shell[None, None, :] * np.ones_like(albedo), c_pumpkin_orange, np.clip(0.45 + 0.48 * raised_f + 0.18 * edge_wear_clean, 0.0, 0.92))
    pb_col = blend_layer(pb_col, hex_to_rgb("#26160B"), recessed_f * 0.60)
    albedo = blend_layer(albedo, pb_col, m_pb_shell)
    rough = rough * (1.0 - m_pb_shell) + 0.25 * m_pb_shell
    metal = metal * (1.0 - m_pb_shell) + 0.84 * m_pb_shell
    detail_n = blend_layer(detail_n, metal_n, m_pb_shell * 0.60)
    base_n = blend_layer(base_n, n_high_med, m_pb_shell * 0.65)

    m_pb_glow_inner = (
        smoothstep(0.0072, 0.0032, d_pb_xy)
        * smoothstep(-0.036, -0.025, z)
        * smoothstep(0.20, 0.55, nz)
    )
    m_pb_glow_halo = (
        smoothstep(0.0102, 0.0064, d_pb_xy)
        * smoothstep(-0.036, -0.025, z)
        * smoothstep(0.15, 0.45, nz)
    ) * (1.0 - m_pb_glow_inner)
    albedo = blend_layer(albedo, c_pumpkin_glow, m_pb_glow_inner)
    albedo = blend_layer(albedo, hex_to_rgb("#6CD638"), m_pb_glow_halo * 0.45)
    rough = rough * (1.0 - m_pb_glow_inner) + 0.12 * m_pb_glow_inner
    metal = metal * (1.0 - m_pb_glow_inner) + 0.0 * m_pb_glow_inner
    emissive = blend_layer(emissive, hex_to_rgb("#E0FFA0"), m_pb_glow_inner)
    emissive = blend_layer(emissive, hex_to_rgb("#4EE83A"), m_pb_glow_halo * 0.36)

    # =========================================================================
    # 12. BAT-WING GLIDER (ULTRA-SMOOTH TITANIUM, ZERO HEX BLEED, SHARP VENT!)
    # =========================================================================
    m_glider = smoothstep(0.294, 0.284, y) * (1.0 - m_boots)
    # Ultra-smooth healed base normal on ALL glider hard surfaces -> ZERO gravelly speckles!
    base_n = blend_layer(base_n, n_high_ultra, m_glider * 0.90)
    base_n = blend_layer(base_n, n_flat, m_glider * 0.16)

    gld_var = np.clip(0.65 * fbm_low + 0.35 * fbm_mid, 0.0, 1.0)
    gld_chamfer = smoothstep(0.46, 0.80, edge_wear_clean) * (1.0 - recessed_rib)
    gld_col = blend_layer(c_glider_gun[None, None, :] * np.ones_like(albedo), c_glider_gun_hi, np.clip(0.30 * gld_var + 0.42 * gld_chamfer, 0.0, 0.66))
    gld_col = blend_layer(gld_col, hex_to_rgb("#111419"), np.clip(recessed_rib * 0.62 + (1.0 - ao_smooth) * 0.44, 0.0, 0.80))
    gld_rough = 0.33 + 0.08 * (1.0 - gld_var) - 0.02 * gld_chamfer
    gld_metal = 0.78
    gld_n = metal_n

    m_footpad_r = box_mask_3d(x, y, z, xr=(-0.195, -0.115), yr=(0.215, 0.290), zr=(-0.085, 0.115), sx=0.010, sy=0.010, sz=0.012)
    m_footpad_l = box_mask_3d(x, y, z, xr=(0.115, 0.205), yr=(0.215, 0.290), zr=(-0.085, 0.115), sx=0.010, sy=0.010, sz=0.012)
    m_footpads = np.clip(m_footpad_r + m_footpad_l, 0.0, 1.0)

    # Hard-edged bronze wing rib mask FIRST (so ZERO purple hex bleeds onto ribs or trailing bevels!)
    wing_region = (
        smoothstep(0.098, 0.114, ax)
        * smoothstep(0.320, 0.298, ax)
        * smoothstep(-0.132, -0.114, z)
        * smoothstep(0.094, 0.072, z)
        * m_glider
        * (1.0 - m_footpads * 0.92)
    )
    rib_relief = smoothstep(0.28, 0.54, raised_rib + 0.24 * convex_clean)
    front_rib_z = 0.088 - 0.175 * np.clip((ax - 0.10) / 0.24, 0.0, 1.0)
    back_rib_z = -0.128 + 0.055 * np.clip((ax - 0.10) / 0.24, 0.0, 1.0)
    m_edge_rib = np.clip(
        smoothstep(0.017, 0.009, np.abs(z - front_rib_z))
        + smoothstep(0.017, 0.009, np.abs(z - back_rib_z)),
        0.0,
        1.0,
    )
    m_bronze_ribs = (
        m_glider
        * np.clip(m_edge_rib * smoothstep(0.088, 0.104, ax) * smoothstep(0.338, 0.318, ax) + 0.88 * rib_relief * smoothstep(0.068, 0.100, ax), 0.0, 1.0)
    )
    m_nose_bronze = box_mask_3d(x, y, z, xr=(-0.085, 0.095), yr=(0.215, 0.285), zr=(-0.06, 0.18), sx=0.01, sy=0.01, sz=0.015) * smoothstep(0.42, 0.72, raised_rib)
    m_bronze_all = smoothstep(0.28, 0.48, np.clip(m_bronze_ribs + m_nose_bronze * 0.80, 0.0, 1.0))

    # Recessed bat-wing panels: royal purple hex mesh (strictly zero overlap with bronze ribs or beveled edges!)
    membrane_angle = smoothstep(0.38, 0.68, np.abs(ny))
    m_hex_panel = (
        wing_region
        * membrane_angle
        * (1.0 - smoothstep(0.02, 0.14, m_bronze_all))
        * (1.0 - smoothstep(0.302, 0.318, ax))
    )
    hex_col = blend_layer(c_glider_hex_line[None, None, :] * np.ones_like(albedo), c_glider_hex_cell, hex_cell)
    hex_col = blend_layer(hex_col, hex_to_rgb("#6248A2"), np.clip(hex_cell * 0.30 * gld_var, 0.0, 0.30))
    hex_col = blend_layer(hex_col, hex_to_rgb("#0D0817"), (1.0 - ao_smooth) * 0.45)

    gld_col = blend_layer(gld_col, hex_col, m_hex_panel)
    gld_rough = gld_rough * (1.0 - m_hex_panel) + (0.34 + 0.14 * hex_edge) * m_hex_panel
    gld_metal = gld_metal * (1.0 - m_hex_panel) + (0.50 - 0.25 * hex_edge) * m_hex_panel
    gld_n = blend_layer(gld_n, hex_n, m_hex_panel)

    # Rich weathered bronze-brass ribs cleanly OVER metal frame
    brz_col = blend_layer(c_glider_bronze[None, None, :] * np.ones_like(albedo), c_glider_bronze_hi, np.clip(0.35 * gld_var + 0.46 * gld_chamfer, 0.0, 0.72))
    brz_col = blend_layer(brz_col, hex_to_rgb("#2C2115"), recessed_rib * 0.52)
    gld_col = blend_layer(gld_col, brz_col, m_bronze_all)
    gld_rough = gld_rough * (1.0 - m_bronze_all) + (0.31 + 0.08 * (1.0 - gld_var)) * m_bronze_all
    gld_metal = gld_metal * (1.0 - m_bronze_all) + 0.76 * m_bronze_all
    gld_n = blend_layer(gld_n, metal_n, m_bronze_all)

    # Smooth brushed-steel forward dagger blades & razor wingtips
    m_gld_blades = m_glider * np.clip(
        smoothstep(0.215, 0.245, z)
        + smoothstep(0.112, 0.145, z) * smoothstep(0.055, 0.085, ax)
        + smoothstep(0.324, 0.340, ax),
        0.0,
        1.0,
    )
    g_blade_col = blend_layer(c_gld_steel_dk[None, None, :] * np.ones_like(albedo), c_gld_steel_hi, np.clip(0.35 + 0.35 * gld_var + 0.25 * gld_chamfer, 0.0, 0.85))
    gld_col = blend_layer(gld_col, g_blade_col, m_gld_blades)
    gld_rough = gld_rough * (1.0 - m_gld_blades) + (0.26 + 0.05 * (1.0 - gld_var)) * m_gld_blades
    gld_metal = gld_metal * (1.0 - m_gld_blades) + 0.84 * m_gld_blades
    gld_n = blend_layer(gld_n, blade_n, m_gld_blades)

    m_cannon = box_mask_3d(x, y, z, xr=(-0.038, -0.012), yr=(0.204, 0.238), zr=(0.130, 0.235), sx=0.004, sy=0.004, sz=0.008) * m_glider
    gld_col = blend_layer(gld_col, brz_col, m_cannon * 0.65)

    albedo = blend_layer(albedo, gld_col, m_glider)
    rough = rough * (1.0 - m_glider) + gld_rough * m_glider
    metal = metal * (1.0 - m_glider) + gld_metal * m_glider
    detail_n = blend_layer(detail_n, gld_n, m_glider)

    # Luminous forward nose thruster bar (measured on NEW bake: y=0.209..0.229, nz>0.40)
    m_vent_core = (
        box_mask_3d(x, y, z, xr=(0.002, 0.062), yr=(0.209, 0.2285), zr=(0.190, 0.217), sx=0.0025, sy=0.0018, sz=0.004)
        * smoothstep(0.40, 0.62, nz)
        * m_glider
    )
    # Subtle pale intake louver rhythm inside nose glow (matches reference!)
    vent_bars = 0.86 + 0.14 * np.cos((x - 0.032) * 2.0 * np.pi / 0.011)
    m_vent_lip = (
        box_mask_3d(x, y, z, xr=(-0.002, 0.066), yr=(0.206, 0.234), zr=(0.188, 0.221), sx=0.004, sy=0.003, sz=0.005)
        * m_glider
    ) * (1.0 - m_vent_core)

    albedo = blend_layer(albedo, hex_to_rgb("#CCFFC0"), m_vent_core)
    albedo = blend_layer(albedo, hex_to_rgb("#5CE664"), m_vent_lip * 0.26)
    rough = rough * (1.0 - m_vent_core) + 0.12 * m_vent_core
    metal = metal * (1.0 - m_vent_core) + 0.0 * m_vent_core
    emissive = blend_layer(emissive, hex_to_rgb("#D2FFC2"), m_vent_core * vent_bars)
    emissive = blend_layer(emissive, hex_to_rgb("#3EE654"), m_vent_lip * 0.18)

    # Crisp twin recessed rear thruster exhaust slits
    m_rear_l = box_mask_3d(x, y, z, xr=(0.003, 0.017), yr=(0.216, 0.223), zr=(-0.095, -0.015), sx=0.002, sy=0.0018, sz=0.008)
    m_rear_r = box_mask_3d(x, y, z, xr=(0.026, 0.040), yr=(0.216, 0.223), zr=(-0.095, -0.015), sx=0.002, sy=0.0018, sz=0.008)
    m_rear_thruster = np.clip(m_rear_l + m_rear_r, 0.0, 1.0) * front_back_mask(nrm, "z", -1.0, 0.38, 0.20) * m_glider
    albedo = blend_layer(albedo, hex_to_rgb("#ACFFA4"), m_rear_thruster * 0.88)
    emissive = blend_layer(emissive, hex_to_rgb("#6CF064"), m_rear_thruster * 0.62)

    # =========================================================================
    # 13. Combine healed/smoothed base normals + procedural micro-normals (RNM)
    # =========================================================================
    final_normal = rnm_combine(base_n, detail_n, strength=0.68, encoded=True)

    rough = np.clip(rough, 0.06, 0.96).astype(np.float32)
    metal = np.clip(metal, 0.0, 0.98).astype(np.float32)
    albedo = np.clip(albedo, 0.0, 1.0).astype(np.float32)
    emissive = np.clip(emissive, 0.0, 1.0).astype(np.float32)

    em_px = int((emissive.max(axis=-1)[valid] > 0.05).sum())
    em_fn = int(((emissive.max(axis=-1) > 0.2) & valid & (y < 0.3) & (z > 0.1)).sum())
    nhz_out = decode_normal_map(final_normal)[..., 2][valid]
    print(f"[paint v5] Zone summary: hood={m_hood_only[valid].mean():.3f} face={m_face[valid].mean():.3f} "
          f"teeth={m_teeth[valid].mean():.4f} lens={m_lens[valid].mean():.4f} rim={m_rim_all[valid].mean():.4f} "
          f"blades={blade_mask[valid].mean():.3f} belt={tan_mask[valid].mean():.3f} "
          f"glider={m_glider[valid].mean():.3f} hex={m_hex_panel[valid].mean():.3f} bronze={m_bronze_all[valid].mean():.3f} "
          f"vent_px={em_fn:,} em_px={em_px:,} out_nrm_z<0={(nhz_out<0).mean()*100:.2f}%")

    paths = save_pbr_maps(
        OUT_DIR,
        albedo_rgb=albedo,
        ao=ao,
        roughness=rough,
        metallic=metal,
        normal_rgb=final_normal,
        valid_mask=valid,
        emissive_rgb=emissive,
        dilate_px=16,
        ao_lift=0.35,
    )
    # Keep emissive gutter dilation tight (3 px) so Three.js mipmaps never bleed glow onto neighbors.
    from PIL import Image as _Image
    from paint_utils import dilate_uv_map
    em_tight = dilate_uv_map(emissive, valid, pixels=3, fill_value=0.0)
    _Image.fromarray(np.clip(em_tight * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(OUT_DIR / "emissive.png")
    print(f"[paint v7] Saved PBR maps (emissive 3px tight dilate) in {time.perf_counter() - t0:.2f}s: {list(paths.keys())}")


if __name__ == "__main__":
    main()
