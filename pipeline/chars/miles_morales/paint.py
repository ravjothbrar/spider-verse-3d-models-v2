"""Synthesize silky-smooth, razor-sharp Spider-Verse PBR maps for Miles Morales (Wave 2 V2)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

CHAR_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = CHAR_DIR.parent.parent
sys.path.insert(0, str(PIPELINE_DIR / "lib"))
sys.path.insert(0, str(CHAR_DIR))

from make_spiders import make_back_spider, make_chest_spider
from paint_utils import (
    blend_layer,
    curvature_from_normals,
    decode_normal_map,
    dilate_uv_map,
    encode_normal_map,
    fbm_3d,
    hex_mesh,
    hex_to_rgb,
    load_baked,
    rnm_combine,
    save_pbr_maps,
    smoothstep,
)

BAKED_DIR = PIPELINE_DIR / "baked" / "miles_morales"
OUT_DIR = CHAR_DIR


def _sample_image_bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sample 2D float32 image at normalized coords u,v in [-1, 1] (+v up)."""
    h, w = img.shape
    px = (u * 0.5 + 0.5) * (w - 1)
    py = (0.5 - v * 0.5) * (h - 1)
    in_bounds = (px >= 0.0) & (px <= w - 1) & (py >= 0.0) & (py <= h - 1)
    px_c = np.clip(px, 0.0, w - 1.0001)
    py_c = np.clip(py, 0.0, h - 1.0001)
    x0 = px_c.astype(np.int32)
    y0 = py_c.astype(np.int32)
    fx = px_c - x0
    fy = py_c - y0
    v00 = img[y0, x0]
    v10 = img[y0, x0 + 1]
    v01 = img[y0 + 1, x0]
    v11 = img[y0 + 1, x0 + 1]
    res = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy
    return np.where(in_bounds, res, 0.0).astype(np.float32)


def _torso_local_coords(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transform world points into Miles's contrapposto-aligned local torso frame."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    cx = np.interp(y, [0.64, 0.74, 0.82, 0.88, 0.94], [-0.016, -0.013, -0.006, -0.002, +0.004]).astype(np.float32)
    cz = np.interp(y, [0.64, 0.74, 0.82, 0.88, 0.94], [+0.022, +0.020, +0.006, -0.002, -0.005]).astype(np.float32)
    dx = x - cx
    dz = z - cz
    yaw = np.deg2rad(15.5)
    cy, sy = np.float32(np.cos(yaw)), np.float32(np.sin(yaw))
    lx = dx * cy + dz * sy
    lz = -dx * sy + dz * cy
    return lx, y, lz, np.array([-sy, 0.0, cy], dtype=np.float32)


def _mix_rgb(c0: np.ndarray, c1: np.ndarray, t: np.ndarray) -> np.ndarray:
    tt = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)[..., None]
    return (c0 * (1.0 - tt) + c1 * tt).astype(np.float32)


def _masked_gaussian_smooth_vec(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized valid-masked Gaussian smoothing avoiding UV gutter bleed."""
    mf = mask.astype(np.float32)
    w = ndimage.gaussian_filter(mf, sigma=sigma)
    out = np.zeros_like(arr, dtype=np.float32)
    safe_w = np.maximum(w, 1e-5)
    for c in range(arr.shape[-1]):
        num = ndimage.gaussian_filter(arr[..., c] * mf, sigma=sigma)
        out[..., c] = num / safe_w
    return out


def _heal_and_smooth_base_normal(
    normal_high_rgb: np.ndarray,
    valid_mask: np.ndarray,
    z_thresh: float = 0.35,
    smooth_sigma: float = 1.6,
    tangent_keep: float = 0.38,
) -> tuple[np.ndarray, int]:
    """Heal negative/grazing normals and smooth out scan ripples & pits cleanly."""
    nh = decode_normal_map(normal_high_rgb)
    finite = np.isfinite(nh).all(axis=-1)
    bad = valid_mask & ((nh[..., 2] < float(z_thresh)) | (~finite))
    good = valid_mask & (~bad)
    n_bad = int(bad.sum())

    healed = nh.copy()
    if bad.any() and good.any():
        _, idx = ndimage.distance_transform_edt(~good, return_indices=True)
        healed[bad] = nh[idx[0][bad], idx[1][bad]]
    healed[~valid_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # Smooth in UV space strictly inside valid islands so seams never bleed
    sm = _masked_gaussian_smooth_vec(healed, valid_mask, sigma=smooth_sigma)
    # Damp subtle scan noise while keeping gentle sculptural form
    xy = sm[..., :2] * float(tangent_keep)
    z_c = np.maximum(sm[..., 2], 0.80)
    out_v = np.concatenate([xy, z_c[..., None]], axis=-1)
    out_v /= np.maximum(np.linalg.norm(out_v, axis=-1, keepdims=True), 1e-6)
    out_v[~valid_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return encode_normal_map(out_v), n_bad


def _masked_gaussian_smooth_scalar(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    mf = mask.astype(np.float32)
    w = ndimage.gaussian_filter(mf, sigma=sigma)
    num = ndimage.gaussian_filter(arr * mf, sigma=sigma)
    return np.where(mask, num / np.maximum(w, 1e-5), arr).astype(np.float32)


def main() -> None:
    print("[miles-v2] Loading Wave 1 watertight baked maps...")
    b = load_baked(BAKED_DIR)
    m = b["valid"]
    h, w = b["shape"]

    # Heal negative/grazing normals (z < 0.35) & smooth out scan dimples/pits
    print("[miles-v2] Healing grazing/negative baked normals & smoothing base surface...")
    n_base_smooth, n_healed = _heal_and_smooth_base_normal(
        b["normal_high"], m, z_thresh=0.35, smooth_sigma=1.6, tangent_keep=0.36
    )
    nh_check = decode_normal_map(n_base_smooth)[m]
    print(f"[miles-v2] Healed {n_healed} bad normals (z<0.35); post valid min_z={nh_check[:,2].min():.4f}, mean_z={nh_check[:,2].mean():.4f}")

    # Mild valid-masked AO smoothing removes high-freq bake speckle while preserving crisp folds
    ao_full_sm = np.clip(_masked_gaussian_smooth_scalar(np.clip(b["ao"], 0.0, 1.0), m, sigma=0.85), 0.0, 1.0)
    # Use smoothed AO slightly lifted so dark seams never turn into black holes
    ao = ao_full_sm[m]
    ao_orig = np.clip(b["ao"][m], 0.0, 1.0)

    pts = b["pos"][m]
    nrm = b["normal_low"][m]
    rf = b["relief_fine"][m]
    rm = b["relief_med"][m]
    rc = b["relief_coarse"][m]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    lx, _, lz, torso_fwd = _torso_local_coords(pts)
    n_torso_z = nrm[:, 0] * torso_fwd[0] + nrm[:, 2] * torso_fwd[2]

    # Ultra-sleek subtle honeycomb micro-weave (NOT coarse bumpy dimples!)
    print("[miles-v2] Computing fine sleek honeycomb micro-weave...")
    _, hex_cell, hex_edge, hex_nrm = hex_mesh(
        b["pos"], b["normal_low"], freq=360.0, line_width=0.075, bevel=0.055, strength=0.16, valid_mask=m
    )
    hex_cell_v = hex_cell[m]
    hex_edge_v = hex_edge[m]

    noise_macro = fbm_3d(pts, freq=14.0, octaves=3, seed=11)
    noise_med = fbm_3d(pts, freq=48.0, octaves=2, seed=23)
    # Curvature from healed smooth normals (never noisy speckles!)
    curv = curvature_from_normals(n_base_smooth, m, radius=3)[m]

    # =========================================================================
    # 0. PREPARE 2048px RAZOR-SHARP DRIPPING GRAFFITI SPIDER EMBLEMS
    # =========================================================================
    print("[miles-v2] Generating 2048px razor-sharp dripping graffiti spiders...")
    chest_solid_img, chest_halo_img = make_chest_spider(2048)
    back_solid_img, back_halo_img = make_back_spider(2048)

    cu = lx / 0.075
    cv = (y - 0.838) / 0.082
    chest_gate = (
        smoothstep(0.015, 0.042, lz)
        * smoothstep(0.28, 0.58, n_torso_z)
        * smoothstep(0.112, 0.090, np.abs(lx))
    )
    cs_solid = _sample_image_bilinear(chest_solid_img, cu, cv) * chest_gate
    cs_halo = _sample_image_bilinear(chest_halo_img, cu, cv) * chest_gate

    bu = (-lx) / 0.077
    bv = (y - 0.818) / 0.090
    back_gate = (
        smoothstep(-0.015, -0.042, lz)
        * smoothstep(0.28, 0.58, -n_torso_z)
        * smoothstep(0.106, 0.084, np.abs(lx))
    )
    bs_solid = _sample_image_bilinear(back_solid_img, bu, bv) * back_gate
    bs_halo = _sample_image_bilinear(back_halo_img, bu, bv) * back_gate

    spider_halo = np.clip(np.maximum(cs_halo, bs_halo), 0.0, 0.28)
    spider_solid = np.clip(np.maximum(cs_solid, bs_solid), 0.0, 1.0)
    # Clean crisp web clearance tightly around the razor-sharp spider vectors
    spider_clear = np.clip(spider_solid * 1.45 + spider_halo * 0.90, 0.0, 1.0)

    # =========================================================================
    # 1. DEEP VELVETY MIDNIGHT-COBALT SUIT (matched to miles_morales_image.png)
    # =========================================================================
    c_obsidian = hex_to_rgb("#060A1B")    # Deep obsidian-indigo base (never dead black)
    c_midnight = hex_to_rgb("#0B1436")    # Saturated midnight-navy midtone
    c_cobalt = hex_to_rgb("#162A6A")      # Rich Spider-Verse sapphire muscle planes
    c_rim_blue = hex_to_rgb("#24459E")    # Crisp electric-cobalt edge highlight
    c_hex_seam = hex_to_rgb("#030612")    # Subtle micro-fabric groove

    muscle_convex = smoothstep(-0.025, 0.055, rc * 1000.0)
    up_lift = smoothstep(-0.10, 0.80, nrm[:, 1])
    side_rim = smoothstep(0.40, 0.92, np.abs(nrm[:, 0])) * (1.0 - 0.25 * smoothstep(-0.2, 0.6, -nrm[:, 1]))
    limb_rim = np.clip(0.55 * side_rim + 0.45 * up_lift * muscle_convex, 0.0, 1.0)
    quad_lift = smoothstep(0.10, 0.62, y) * smoothstep(0.65, 0.92, 1.0 - np.abs(nrm[:, 1])) * (0.45 + 0.55 * muscle_convex)
    fabric_var = 0.94 + 0.12 * noise_macro

    albedo = c_obsidian[None, :] * fabric_var[:, None]
    mid_w = np.clip((0.36 + 0.40 * up_lift + 0.24 * muscle_convex) * (0.50 + 0.50 * ao), 0.0, 1.0)
    albedo = blend_layer(albedo, c_midnight, mid_w * 0.78)
    cobalt_w = np.clip((0.26 * limb_rim + 0.24 * quad_lift + 0.18 * smoothstep(0.06, 0.42, curv)) * (0.52 + 0.48 * ao), 0.0, 1.0)
    albedo = blend_layer(albedo, c_cobalt, cobalt_w * 0.72)
    rim_hi = np.clip(smoothstep(0.60, 0.96, np.abs(nrm[:, 0])) * smoothstep(-0.05, 0.55, nrm[:, 1] + 0.30) * ao, 0.0, 1.0)
    albedo = blend_layer(albedo, c_rim_blue, rim_hi * 0.38)

    # Subtle silky honeycomb weave sheen (zero coarse scaly look!)
    hex_cell_tint = blend_layer(albedo, c_cobalt * 1.12, np.clip(0.10 + 0.10 * limb_rim, 0.0, 0.20))
    albedo = blend_layer(albedo, hex_cell_tint, hex_cell_v * 0.45)
    albedo = blend_layer(albedo, c_hex_seam, hex_edge_v * 0.26)

    ao_tint = np.clip(0.60 + 0.40 * ao, 0.54, 1.0)
    albedo *= ao_tint[:, None]

    # Silky smooth satin-cobalt finish with gentle sapphire Fresnel tint
    roughness = 0.44 - 0.06 * hex_cell_v + 0.03 * hex_edge_v + 0.02 * (noise_med - 0.5)
    metallic = 0.08 + 0.16 * hex_cell_v + 0.08 * limb_rim * hex_cell_v
    hex_nrm_w = np.full(len(pts), 0.16, dtype=np.float32)

    # =========================================================================
    # 2. RAZOR-FINE CONTINUOUS COOL SILVER-BLUE WEBBING (ref-matched!)
    # =========================================================================
    print("[miles-v2] Extracting razor-thin crisp silver-blue webbing...")
    # Drive strictly from high-frequency relief_fine so broad muscle/waist/hip slopes
    # NEVER turn into thick chalky silver blotches!
    rf_mm = rf * 1000.0
    head_boost = smoothstep(0.89, 0.96, y)
    w_lo = 0.0029 - 0.0007 * head_boost
    w_hi = 0.0054 - 0.0008 * head_boost
    web_ridge = smoothstep(w_lo, w_hi, rf_mm)
    web_groove = smoothstep(-0.0020, -0.0048, rf_mm)

    in_head_neck = smoothstep(0.916, 0.940, y)
    t_abs_lx = np.abs(lx)
    # Clean crisp waist V-cut matching the actual sculpted waist web band (no hip blotch!)
    waist_v_front = 0.648 + smoothstep(0.010, 0.064, t_abs_lx) * 0.072
    waist_v_back = 0.674 + smoothstep(0.014, 0.072, t_abs_lx) * 0.044
    is_front_torso = smoothstep(-0.012, 0.022, lz)
    waist_cut = waist_v_front * is_front_torso + waist_v_back * (1.0 - is_front_torso)
    in_torso_web = smoothstep(waist_cut - 0.004, waist_cut + 0.006, y) * smoothstep(0.112, 0.088, t_abs_lx)

    is_arm_r = (x < -0.115) & (z < 0.015) & (y > 0.570)
    is_arm_l = (x > +0.095) & (z > -0.015) & (y > 0.562)
    in_arm_upper = smoothstep(0.68, 0.76, y) * smoothstep(0.082, 0.105, t_abs_lx)
    in_arm_lower = np.where(is_arm_r | is_arm_l, 1.0, 0.0).astype(np.float32) * smoothstep(0.562, 0.585, y)
    in_arms_web = np.maximum(in_arm_upper, in_arm_lower)
    in_legs_suppress = smoothstep(0.645, 0.618, y) * (1.0 - np.where(is_arm_r | is_arm_l, 1.0, 0.0).astype(np.float32))
    web_zone = np.clip(np.maximum(np.maximum(in_head_neck, in_torso_web), in_arms_web) * (1.0 - in_legs_suppress), 0.0, 1.0)

    # Refined sleek steel-silver-blue webs matching miles_morales_image.png
    c_web_lo = hex_to_rgb("#3C4D72")
    c_web_hi = hex_to_rgb("#6F86B8")
    c_web_head_hi = hex_to_rgb("#8AA4D6")
    web_col = _mix_rgb(c_web_lo, c_web_hi, np.clip(web_ridge * 0.70 + 0.30 * up_lift, 0.0, 1.0))
    web_col = _mix_rgb(web_col, c_web_head_hi, head_boost * 0.48)

    web_suppress = 1.0 - 0.96 * spider_clear
    albedo = blend_layer(albedo, hex_to_rgb("#03050C"), web_groove * web_zone * web_suppress * 0.36)
    web_alpha = np.clip(web_ridge * web_zone * web_suppress * (0.50 + 0.18 * head_boost), 0.0, 0.68)
    albedo = blend_layer(albedo, web_col, web_alpha)
    roughness = roughness * (1.0 - web_alpha * 0.24) + 0.36 * (web_alpha * 0.24)
    metallic = metallic * (1.0 - web_alpha * 0.20) + 0.22 * (web_alpha * 0.20)

    # =========================================================================
    # 3. RAZOR-SHARP CONTINUOUS CRIMSON SHOULDER V-YOKE (zero steps/notches!)
    # =========================================================================
    print("[miles-v2] Painting razor-sharp continuous crimson shoulder V-yoke...")
    c_red = hex_to_rgb("#DB1B21")
    c_red_hi = hex_to_rgb("#EF292E")
    c_red_dark = hex_to_rgb("#8A0D13")

    # Single smooth continuous upper collar seam wrapping cleanly from front->side->back
    # (no flat artificial horizontal bar!)
    lz_abs = np.abs(lz)
    front_w = smoothstep(-0.025, 0.025, lz)  # smooth 1 front -> 0 back
    collar_top_y = 0.946 - 0.004 * (1.0 - front_w) * smoothstep(0.06, 0.0, t_abs_lx)

    # Sleek tapered deltoid V-point on outer shoulder (symmetric continuous curve over lz!)
    # lz centered around ~0.002 on deltoid midline; tapers cleanly down to y=0.838
    deltoid_lz = lz - 0.002
    v_sharp = np.clip(1.0 - np.abs(deltoid_lz) / 0.056, 0.0, 1.0)
    sleeve_y_min = 0.902 - 0.062 * (v_sharp ** 1.35)

    # Front chest inner V edge (curves inward smoothly toward collar)
    front_in_x = 0.085 - 0.025 * smoothstep(0.870, 0.946, y)
    in_front_ok = smoothstep(front_in_x - 0.0018, front_in_x + 0.0018, t_abs_lx)

    # Back trapezius V edge (sleek chevron dipping to y=0.892 between shoulder blades, sweeping smoothly to collar)
    back_v_curve = 0.892 + 0.042 * np.clip(t_abs_lx / 0.095, 0.0, 1.0) ** 1.5
    # On the deltoid cap (t_abs_lx > 0.070), smoothly merge into the continuous sleeve V-point!
    back_lower_y = back_v_curve * (1.0 - smoothstep(0.068, 0.090, t_abs_lx)) + sleeve_y_min * smoothstep(0.068, 0.090, t_abs_lx)
    in_back_ok = smoothstep(back_lower_y - 0.0018, back_lower_y + 0.0018, y)

    # Combine smoothly across front/side/back using ONE continuous field (zero corner notch!)
    lower_bound_front = sleeve_y_min
    in_front_yoke = in_front_ok * smoothstep(lower_bound_front - 0.0018, lower_bound_front + 0.0018, y)
    yoke_body = in_front_yoke * front_w + in_back_ok * (1.0 - front_w)

    # Lateral deltoid cap fill so outer shoulder stays 100% solid crimson across lz=0
    side_cap = (
        smoothstep(0.072, 0.086, t_abs_lx)
        * smoothstep(sleeve_y_min - 0.0018, sleeve_y_min + 0.0018, y)
        * smoothstep(0.074, 0.048, np.abs(deltoid_lz))
    )
    not_armpit = smoothstep(0.028, 0.058, np.abs(nrm[:, 0]) + smoothstep(0.30, 0.78, nrm[:, 1]))
    in_collar_cap = smoothstep(collar_top_y + 0.0020, collar_top_y - 0.0020, y)
    yoke_raw = np.clip(np.maximum(yoke_body, side_cap * not_armpit) * in_collar_cap, 0.0, 1.0)

    # Keep small crisp neck-hole exclusion strictly above collar curve (no red on neck webbing)
    yoke_final = smoothstep(0.42, 0.58, yoke_raw)
    yoke_seam_line = smoothstep(0.14, 0.42, yoke_raw) * (1.0 - yoke_final)

    red_yoke_col = _mix_rgb(c_red_dark, c_red, np.clip(0.46 + 0.54 * ao, 0.0, 1.0))
    red_yoke_col = blend_layer(red_yoke_col, c_red_hi, np.clip(0.26 * up_lift + 0.16 * muscle_convex, 0.0, 0.36))
    red_yoke_col = blend_layer(red_yoke_col, c_red_dark * 0.86, hex_edge_v * 0.12)

    albedo = blend_layer(albedo, hex_to_rgb("#040610"), yoke_seam_line * 0.42)
    albedo = blend_layer(albedo, red_yoke_col, yoke_final)
    roughness = roughness * (1.0 - yoke_final) + (0.44 - 0.04 * hex_cell_v) * yoke_final
    metallic = metallic * (1.0 - yoke_final) + 0.04 * yoke_final
    hex_nrm_w = hex_nrm_w * (1.0 - yoke_final) + 0.10 * yoke_final

    # =========================================================================
    # 4. STAMP RAZOR-SHARP 2048px GRAFFITI CHEST & BACK SPIDERS
    # =========================================================================
    print("[miles-v2] Stamping vivid razor-sharp chest & back spiders...")
    c_spray_edge = hex_to_rgb("#A8121B")
    c_spray_red = hex_to_rgb("#EC1D24")
    c_spray_hi = hex_to_rgb("#FA3032")
    spray_col = _mix_rgb(c_spray_red, c_spray_hi, np.clip(0.32 + 0.25 * up_lift, 0.0, 0.60))
    spray_col *= (0.84 + 0.16 * ao)[:, None]

    albedo = blend_layer(albedo, c_spray_edge, spider_halo * 0.55)
    albedo = blend_layer(albedo, spray_col, spider_solid)
    # Vivid matte-satin crimson graphics sitting cleanly flat on top of suit weave
    roughness = roughness * (1.0 - spider_solid) + 0.38 * spider_solid
    metallic = metallic * (1.0 - spider_solid) + 0.03 * spider_solid
    hex_nrm_w = hex_nrm_w * (1.0 - spider_solid * 0.92)

    # =========================================================================
    # 5. RAZOR-SHARP CRIMSON HANDS (strict y > 0.450 leg guard, clean cuff!)
    # =========================================================================
    print("[miles-v2] Painting razor-sharp crimson hands (y > 0.450)...")
    hand_r_zone = (x < -0.122) & (z < 0.005) & (y > 0.450) & (y < 0.625)
    hand_l_zone = (x > +0.098) & (z > +0.025) & (y > 0.450) & (y < 0.615)

    # Clean sculpted wrist/knuckle taper (subtle tilt, ZERO noisy speckle cloud!)
    hr_y_cut = 0.566 + 0.007 * smoothstep(-0.2, 0.6, nrm[:, 2])
    hl_y_cut = 0.556 + 0.007 * smoothstep(-0.2, 0.6, nrm[:, 2])

    hr_mask = np.where(hand_r_zone, smoothstep(hr_y_cut + 0.0028, hr_y_cut - 0.0028, y), 0.0).astype(np.float32)
    hl_mask = np.where(hand_l_zone, smoothstep(hl_y_cut + 0.0028, hl_y_cut - 0.0028, y), 0.0).astype(np.float32)
    hands_mask = np.clip(np.maximum(hr_mask, hl_mask), 0.0, 1.0)

    hr_seam = np.where(hand_r_zone, smoothstep(hr_y_cut + 0.0050, hr_y_cut + 0.0028, y) * (1.0 - hr_mask), 0.0).astype(np.float32)
    hl_seam = np.where(hand_l_zone, smoothstep(hl_y_cut + 0.0050, hl_y_cut + 0.0028, y) * (1.0 - hl_mask), 0.0).astype(np.float32)
    hands_seam = np.clip(np.maximum(hr_seam, hl_seam), 0.0, 1.0)

    hand_col = _mix_rgb(hex_to_rgb("#9E1017"), hex_to_rgb("#E62026"), np.clip(0.45 + 0.55 * ao, 0.0, 1.0))
    hand_col = blend_layer(hand_col, hex_to_rgb("#F43234"), np.clip(0.22 * up_lift, 0.0, 0.28))
    albedo = blend_layer(albedo, hex_to_rgb("#040610"), hands_seam * 0.45)
    albedo = blend_layer(albedo, hand_col, hands_mask)
    roughness = roughness * (1.0 - hands_mask) + (0.40 - 0.03 * hex_cell_v) * hands_mask
    metallic = metallic * (1.0 - hands_mask) + 0.04 * hands_mask
    hex_nrm_w = hex_nrm_w * (1.0 - hands_mask * 0.65)

    # =========================================================================
    # 6. RAZOR-SHARP CRIMSON BOOT SOLES (locked to seams_v2_diag.png y=0.0114!)
    # =========================================================================
    print("[miles-v2] Painting razor-sharp crimson boot soles...")
    is_sole_bot = smoothstep(0.0124, 0.0104, y)
    upper_instep_excl = smoothstep(0.0092, 0.0112, y) * smoothstep(0.09, 0.24, nrm[:, 1])
    sole_mask = np.clip(is_sole_bot * (1.0 - upper_instep_excl), 0.0, 1.0)
    sole_seam = (
        smoothstep(0.0138, 0.0122, y)
        * smoothstep(0.0106, 0.0120, y)
        * smoothstep(0.42, 0.08, nrm[:, 1])
        * (1.0 - sole_mask)
    )

    sole_col = _mix_rgb(hex_to_rgb("#961016"), hex_to_rgb("#DC1E24"), np.clip(0.45 + 0.55 * ao, 0.0, 1.0))
    albedo = blend_layer(albedo, hex_to_rgb("#040610"), sole_seam * 0.55)
    albedo = blend_layer(albedo, sole_col, sole_mask)
    roughness = roughness * (1.0 - sole_mask) + 0.58 * sole_mask
    metallic = metallic * (1.0 - sole_mask) + 0.02 * sole_mask
    hex_nrm_w = hex_nrm_w * (1.0 - sole_mask * 0.95)

    # =========================================================================
    # 7. 100% SOLID BRIGHT GLOWING WHITE LENSES & UNIFORM CRIMSON RIMS
    # =========================================================================
    print("[miles-v2] Painting 100% solid glowing white lenses & sharp uniform crimson rims...")
    eye_data = np.load(OUT_DIR / "eye_masks.npz")
    hcx = float(eye_data["hcx"])
    hcz = float(eye_data["hcz"])
    t_min = float(eye_data["t_min"])
    t_max = float(eye_data["t_max"])
    y_min = float(eye_data["y_min"])
    y_max = float(eye_data["y_max"])
    lens_img = eye_data["lens"].astype(np.float32)
    outer_img = eye_data["outer"].astype(np.float32)
    # Slight dilation of outer mask for anti-glare collar right around the crimson frame
    outer_collar_img = ndimage.grey_dilation(outer_img, size=(7, 7)).astype(np.float32)

    theta = np.arctan2(x - hcx, z - hcz)
    face_front = (
        smoothstep(1.005, 1.015, y)
        * smoothstep(1.112, 1.100, y)
        * smoothstep(0.015, 0.036, z)
        * smoothstep(-0.22, 0.15, nrm[:, 2])
    )
    eu = (theta - t_min) / (t_max - t_min) * 2.0 - 1.0
    ev = (y - y_min) / (y_max - y_min) * 2.0 - 1.0
    eye_sel = face_front > 0.001
    eye_lens = np.zeros(len(pts), dtype=np.float32)
    eye_outer = np.zeros(len(pts), dtype=np.float32)
    eye_collar = np.zeros(len(pts), dtype=np.float32)
    eye_lens[eye_sel] = _sample_image_bilinear(lens_img, eu[eye_sel], ev[eye_sel]) * face_front[eye_sel]
    eye_outer[eye_sel] = _sample_image_bilinear(outer_img, eu[eye_sel], ev[eye_sel]) * face_front[eye_sel]
    eye_collar[eye_sel] = _sample_image_bilinear(outer_collar_img, eu[eye_sel], ev[eye_sel]) * face_front[eye_sel]
    # Crisp AA hardening on eye outer/inner borders so zero muddy transition exists
    eye_lens = smoothstep(0.28, 0.72, eye_lens)
    eye_outer = smoothstep(0.28, 0.72, eye_outer)
    eye_rim = np.clip(eye_outer - eye_lens, 0.0, 1.0)
    eye_flat_collar = np.clip(eye_collar - eye_outer, 0.0, 1.0)

    # Anti-glare socket border outside red frame (damps socket-ridge white glare)
    roughness = roughness * (1.0 - eye_flat_collar * 0.50) + 0.54 * (eye_flat_collar * 0.50)
    metallic = metallic * (1.0 - eye_flat_collar * 0.60) + 0.04 * (eye_flat_collar * 0.60)

    # Crisp uniform satin crimson rims (no white plastic glare!)
    c_eye_rim = hex_to_rgb("#DE1B22")
    c_eye_rim_dark = hex_to_rgb("#9E1017")
    rim_col = _mix_rgb(c_eye_rim_dark, c_eye_rim, np.clip(0.70 + 0.30 * ao, 0.0, 1.0))
    albedo = blend_layer(albedo, rim_col, eye_rim)
    roughness = roughness * (1.0 - eye_rim) + 0.36 * eye_rim
    metallic = metallic * (1.0 - eye_rim) + 0.05 * eye_rim
    hex_nrm_w = hex_nrm_w * (1.0 - eye_rim)

    # 100% solid bright pure white lenses — ZERO hex lines, ZERO web lines, ZERO noise!
    c_lens = hex_to_rgb("#F9FCFF")
    albedo = blend_layer(albedo, c_lens, eye_lens)
    roughness = roughness * (1.0 - eye_lens) + 0.22 * eye_lens
    metallic = metallic * (1.0 - eye_lens) + 0.0 * eye_lens
    hex_nrm_w = hex_nrm_w * (1.0 - eye_lens)

    # Bright uniform Spider-Verse eye glow (calibrated for --emissive-strength 1.0!)
    em_strength_lens = 0.88 * eye_lens
    emissive = em_strength_lens[:, None] * hex_to_rgb("#F2F7FF")[None, :]

    # Flatten sculpted socket normal completely under lenses & rims + soften collar
    flat_nrm_w = np.clip(np.maximum(np.maximum(eye_lens, eye_rim), eye_flat_collar * 0.88), 0.0, 1.0)
    # Also flatten spider decal surface slightly for razor-smooth printed look
    flat_nrm_w = np.maximum(flat_nrm_w, spider_solid * 0.45)

    # Lift AO to 1.0 inside glowing white lenses so zero dark crease leaks into eyes
    ao_out_valid = ao_orig * (1.0 - eye_lens) + 1.0 * eye_lens
    ao_out_valid = ao_out_valid * (1.0 - eye_rim * 0.65) + 0.94 * (eye_rim * 0.65)

    # Quick QA assertions
    shin_check = (y > 0.04) & (y < 0.40)
    shin_red_px = int((albedo[shin_check, 0] > 0.35).sum())
    print(f"[miles-v2] QA check — lower-leg red leak texels (y∈[0.04,0.40]): {shin_red_px}")
    assert shin_red_px == 0, f"Unexpected red leak on lower legs: {shin_red_px}"

    # =========================================================================
    # 8. COMBINE SMOOTH NORMALS, FILL PINHOLES, SAVE & TIGHTEN EMISSIVE (2 px!)
    # =========================================================================
    print("[miles-v2] Combining healed smooth normals + subtle micro-weave via RNM...")
    albedo_full = np.zeros((h, w, 3), dtype=np.float32)
    rough_full = np.full((h, w), 0.44, dtype=np.float32)
    metal_full = np.zeros((h, w), dtype=np.float32)
    em_full = np.zeros((h, w, 3), dtype=np.float32)
    ao_full = b["ao"].copy()
    hex_w_full = np.zeros((h, w), dtype=np.float32)
    flat_w_full = np.zeros((h, w), dtype=np.float32)

    albedo_full[m] = albedo
    rough_full[m] = roughness
    metal_full[m] = metallic
    em_full[m] = emissive
    ao_full[m] = ao_out_valid
    hex_w_full[m] = hex_nrm_w
    flat_w_full[m] = flat_nrm_w

    # Close any isolated 1-px valid-mask pinholes inside glowing eye lenses across ALL maps!
    eye_uv_mask = em_full[..., 0] > 0.15
    eye_uv_filled = ndimage.binary_fill_holes(eye_uv_mask)
    pinholes = eye_uv_filled & (~eye_uv_mask)
    n_pinholes = int(pinholes.sum())
    if n_pinholes > 0:
        print(f"[miles-v2] Filling {n_pinholes} interior eye-lens pinhole(s) across all maps!")
        _, pidx = ndimage.distance_transform_edt(~eye_uv_mask, return_indices=True)
        albedo_full[pinholes] = albedo_full[pidx[0][pinholes], pidx[1][pinholes]]
        rough_full[pinholes] = rough_full[pidx[0][pinholes], pidx[1][pinholes]]
        metal_full[pinholes] = metal_full[pidx[0][pinholes], pidx[1][pinholes]]
        em_full[pinholes] = em_full[pidx[0][pinholes], pidx[1][pinholes]]
        ao_full[pinholes] = 1.0
        flat_w_full[pinholes] = 1.0
        m_save = m | pinholes
    else:
        m_save = m

    n_step1 = rnm_combine(n_base_smooth, hex_nrm, strength=0.35)
    nb_v = decode_normal_map(n_base_smooth)
    nh_v = decode_normal_map(n_step1)
    n_mix = nb_v * (1.0 - hex_w_full[..., None]) + nh_v * hex_w_full[..., None]
    flat_vec = np.zeros_like(n_mix)
    flat_vec[..., 2] = 1.0
    n_mix = n_mix * (1.0 - flat_w_full[..., None]) + flat_vec * flat_w_full[..., None]
    n_mix /= np.maximum(np.linalg.norm(n_mix, axis=-1, keepdims=True), 1e-6)
    normal_final = encode_normal_map(n_mix)

    # Final safety check: zero negative/grazing normals on valid mask!
    nf_v = decode_normal_map(normal_final)[m_save]
    n_neg = int((nf_v[:, 2] < 0.35).sum())
    print(f"[miles-v2] Final normal check: min_z={nf_v[:,2].min():.4f}, mean_z={nf_v[:,2].mean():.4f}, z<0.35={n_neg}")
    assert n_neg == 0, f"Residual grazing/negative normals: {n_neg}"

    print("[miles-v2] Saving PBR maps (dilate_px=16 for albedo/orm/normal)...")
    save_pbr_maps(
        OUT_DIR,
        albedo_rgb=albedo_full,
        ao=ao_full,
        roughness=rough_full,
        metallic=metal_full,
        normal_rgb=normal_final,
        valid_mask=m_save,
        emissive_rgb=em_full,
        dilate_px=16,
        ao_lift=0.25,
    )

    # Overwrite emissive.png with TIGHT 2 px UV dilation (prevents WebGL mipmap bleed onto red/cobalt islands!)
    em_tight = dilate_uv_map(np.clip(em_full, 0.0, 1.0), m_save, pixels=2, fill_value=0.0)
    em_u8 = np.clip(np.round(em_tight * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(em_u8, mode="RGB").save(OUT_DIR / "emissive.png")

    em_valid = (em_full[..., 0] > 0.05) & m_save
    em_dil = em_u8[..., 0] > 12
    em_gutter = em_dil & (~m_save)
    non_em_valid = m_save & (~em_valid)
    d_to_non_em = ndimage.distance_transform_edt(~non_em_valid)
    min_d = float(d_to_non_em[em_gutter].min()) if em_gutter.any() else 999.0
    print(
        f"[miles-v2] Emissive UV hygiene (2px dilate): valid={int(em_valid.sum())} px, "
        f"dilated_total={int(em_dil.sum())} px, gutter={int(em_gutter.sum())} px, "
        f"min_dist_to_non_em_island={min_d:.2f} px, holes={n_pinholes}"
    )
    print(f"[miles-v2] V2 PBR maps saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
