#!/usr/bin/env python3
"""AAA Spider-Verse V2 PBR texture painter for Pavitr Prabhakar (indian_spiderman).

Key V2 upgrades against the watertight Wave 1 bake (85,000 tris, +76.5/+76.8mm gap):
- Heals ALL negative/grazing baked normals (`nrm_z < 0.35`, including the occluded
  front-waist double-wall pocket and lower-neck collar seam crease) via valid-good
  normalized Gaussian propagation + UV-island-safe adaptive normal smoothing.
- Smooths AO and eliminates raw high-frequency `rf` darkening/pitting across suit,
  dhoti, sash, hands, mask, hair, and gold jewelry for a silky, solid, hole-free look.
- Snaps chest spider, back geometric emblem, shoulder mandalas, eye lenses, chin mask,
  mandarin collar, dhoti curved hems, right bracer, left bangle, and shin panels to
  sub-millimeter Wave 1 sculpted coordinates.
- Saves `emissive.png` separately with tight `3 px` UV dilation (zero WebGL halo).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

PIPELINE = Path("/home/antigravity/spider_pipeline")
sys.path.insert(0, str(PIPELINE / "lib"))

from paint_utils import (
    aa_mask,
    blend_layer,
    brushed_metal,
    cloth_weave,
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
    sdf_polygon_2d,
    sdf_segment_2d,
    smoothstep,
    triplanar_weights,
)

BAKED_DIR = PIPELINE / "baked" / "indian_spiderman"
OUT_DIR = PIPELINE / "chars" / "indian_spiderman"
MAPS_DIR = OUT_DIR / "maps"

# Character symmetry midline in glTF X (verified on Wave 1 chest spider / collar / flap).
XC = np.float32(-0.0042)

# Rigid shoulder abduction parameters from fix_indian_mesh.py (un-rotation of arms).
PIV_R = np.array([-0.122, 0.876, -0.025], dtype=np.float32)
PIV_L = np.array([0.114, 0.876, -0.025], dtype=np.float32)
ARM_DEG = 13.0


def _masked_gaussian_2d(arr: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized convolution Gaussian blur staying strictly inside masked UV islands."""
    w = weight.astype(np.float32)
    denom = ndimage.gaussian_filter(w, sigma=sigma, mode="nearest")
    if arr.ndim == 2:
        num = ndimage.gaussian_filter(arr.astype(np.float32) * w, sigma=sigma, mode="nearest")
        return np.where(denom > 1e-6, num / np.maximum(denom, 1e-6), 0.0).astype(np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[2]):
        num = ndimage.gaussian_filter(arr[..., c].astype(np.float32) * w, sigma=sigma, mode="nearest")
        out[..., c] = np.where(denom > 1e-6, num / np.maximum(denom, 1e-6), 0.0)
    return out


def _normalize_vecs(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    flat = np.zeros_like(v, dtype=np.float32)
    flat[..., 2] = 1.0
    return np.where(norm > 1e-6, v / np.maximum(norm, 1e-6), flat).astype(np.float32)


def heal_and_smooth_normals(
    normal_high_rgb: np.ndarray,
    valid: np.ndarray,
    z_min: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Heal negative/grazing tangent normals and build smooth multi-scale bases.

    Returns ``(n_healed_vec, n_med_rgb, n_strong_rgb, healed_count)``.
    """
    n_raw = decode_normal_map(normal_high_rgb)
    bad = valid & (n_raw[..., 2] < float(z_min))
    healed_count = int(bad.sum())

    good = valid & (n_raw[..., 2] >= float(z_min))
    # Propagate nearest good normal within UV charts via Euclidean distance transform;
    # fall back to flat (0,0,1) for deep fully-occluded pockets (e.g. front-waist pocket).
    if good.any():
        dists, idxs = ndimage.distance_transform_edt(~good, return_distances=True, return_indices=True)
        n_prop = n_raw[idxs[0], idxs[1]].copy()
        far = dists > 14.0
        n_prop[far] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        n_prop = np.zeros_like(n_raw, dtype=np.float32)
        n_prop[..., 2] = 1.0

    n_healed = np.where((~good)[..., None], n_prop, n_raw).astype(np.float32)
    # Clamp minimum Z on healed vectors & smooth slightly around healed seams.
    n_healed[..., 2] = np.maximum(n_healed[..., 2], 0.42)
    n_healed = _normalize_vecs(n_healed)

    # Also detect sharp outlier spikes relative to local median-like smooth mean
    w_v = valid.astype(np.float32)
    n_ref = _normalize_vecs(_masked_gaussian_2d(n_healed, w_v, sigma=3.0))
    dev = np.linalg.norm(n_healed - n_ref, axis=-1)
    spike = valid & (dev > 0.65)
    n_clean = np.where(spike[..., None], n_ref, n_healed).astype(np.float32)
    # Gently blend repaired islands so zero hard patch seams appear.
    bad_halo = ndimage.gaussian_filter((bad | spike).astype(np.float32), sigma=2.0, mode="nearest")
    bad_halo = np.clip(bad_halo * 1.4, 0.0, 1.0)
    n_clean = _normalize_vecs(n_clean * (1.0 - bad_halo[..., None]) + n_ref * bad_halo[..., None])
    n_clean[..., 2] = np.maximum(n_clean[..., 2], 0.48)
    n_clean = _normalize_vecs(n_clean)

    # Build clean multi-scale smoothed bases inside UV islands (zero gutter bleed!)
    n_med = _normalize_vecs(_masked_gaussian_2d(n_clean, w_v, sigma=2.2))
    n_strong = _normalize_vecs(_masked_gaussian_2d(n_clean, w_v, sigma=4.8))
    n_med[..., 2] = np.maximum(n_med[..., 2], 0.55)
    n_strong[..., 2] = np.maximum(n_strong[..., 2], 0.62)
    n_med = _normalize_vecs(n_med)
    n_strong = _normalize_vecs(n_strong)

    return n_clean, encode_normal_map(n_med), encode_normal_map(n_strong), healed_count


def heal_and_smooth_ao(ao_raw: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove scan-pit AO black pinholes and produce clean soft/broad AO maps."""
    ao_c = np.clip(ao_raw.astype(np.float32), 0.0, 1.0)
    good = valid & (ao_c >= 0.14)
    if good.any():
        dists, idxs = ndimage.distance_transform_edt(~good, return_distances=True, return_indices=True)
        ao_p = ao_c[idxs[0], idxs[1]]
        ao_filled = np.where(valid & (ao_c < 0.14) & (dists <= 8.0), 0.65 * ao_p + 0.35 * ao_c, ao_c)
    else:
        ao_filled = ao_c
    w_v = valid.astype(np.float32)
    ao_soft = np.clip(_masked_gaussian_2d(ao_filled, w_v, sigma=2.4), 0.0, 1.0)
    ao_broad = np.clip(_masked_gaussian_2d(ao_filled, w_v, sigma=5.2), 0.0, 1.0)
    return ao_soft, ao_broad


def unrotate_point_z(pos: np.ndarray, pivot: np.ndarray, deg: float) -> np.ndarray:
    """Rotate 3D points around Z axis passing through `pivot` by `deg`."""
    rad = np.deg2rad(deg)
    ca, sa = np.float32(np.cos(rad)), np.float32(np.sin(rad))
    dx = pos[..., 0] - pivot[0]
    dy = pos[..., 1] - pivot[1]
    out = np.empty_like(pos)
    out[..., 0] = ca * dx - sa * dy + pivot[0]
    out[..., 1] = sa * dx + ca * dy + pivot[1]
    out[..., 2] = pos[..., 2]
    return out


def sdf_polyline(u: np.ndarray, v: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    """Unsigned distance to an open polyline."""
    d = np.full(u.shape, 1e9, dtype=np.float32)
    for i in range(len(pts) - 1):
        seg = sdf_segment_2d(u, v, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        d = np.minimum(d, seg)
    return d


def sdf_polyline_taper(
    u: np.ndarray,
    v: np.ndarray,
    pts: list[tuple[float, float, float]],
) -> np.ndarray:
    """Signed distance to a tapered polyline of `(x, y, half_width)` nodes (negative inside)."""
    sd = np.full(u.shape, 1e9, dtype=np.float32)
    for i in range(len(pts) - 1):
        x0, y0, r0 = pts[i]
        x1, y1, r1 = pts[i + 1]
        px = u - np.float32(x0)
        py = v - np.float32(y0)
        bx = np.float32(x1 - x0)
        by = np.float32(y1 - y0)
        denom = max(float(bx * bx + by * by), 1e-12)
        h = np.clip((px * bx + py * by) / denom, 0.0, 1.0)
        dist = np.hypot(px - bx * h, py - by * h)
        rad = np.float32(r0) + np.float32(r1 - r0) * h
        sd = np.minimum(sd, dist - rad)
    return sd


def interp_curve_x(y: np.ndarray, pts_yx: list[tuple[float, float]]) -> np.ndarray:
    """Piecewise linear X(Y) curve from sorted `(y, x)` knots."""
    ys = np.array([p[0] for p in pts_yx], dtype=np.float32)
    xs = np.array([p[1] for p in pts_yx], dtype=np.float32)
    return np.interp(y, ys, xs).astype(np.float32)


def build_woven_plaid(
    pos: np.ndarray,
    nrm: np.ndarray,
    base_hex: str,
    light_hex: str,
    dark_hex: str,
    freq: float = 112.0,
) -> np.ndarray:
    """Crisp, clean 3D-space triplanar cerulean-blue woven-plaid grid (zero noise, zero UV seams)."""
    w = triplanar_weights(nrm, sharpness=6.5)
    f = np.float32(freq * 2.0 * np.pi)

    def _plaid_2d(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        su1 = 0.5 + 0.5 * np.cos(u * f)
        sv1 = 0.5 + 0.5 * np.cos(v * f)
        bu = smoothstep(0.36, 0.66, su1)
        bv = smoothstep(0.36, 0.66, sv1)
        fu = smoothstep(0.80, 0.94, 0.5 + 0.5 * np.cos(u * f * 2.0 + np.pi))
        fv = smoothstep(0.80, 0.94, 0.5 + 0.5 * np.cos(v * f * 2.0 + np.pi))
        dark_cross = 0.48 * (bu + bv) + 0.30 * (bu * bv)
        light_tick = 0.52 * (fu + fv) * (1.0 - 0.60 * bu * bv)
        return dark_cross.astype(np.float32), light_tick.astype(np.float32)

    dx, lx = _plaid_2d(pos[..., 2], pos[..., 1])
    dy, ly = _plaid_2d(pos[..., 0], pos[..., 2])
    dz, lz = _plaid_2d(pos[..., 0], pos[..., 1])
    dark_fac = np.clip(w[..., 0] * dx + w[..., 1] * dy + w[..., 2] * dz, 0.0, 1.0)
    light_fac = np.clip(w[..., 0] * lx + w[..., 1] * ly + w[..., 2] * lz, 0.0, 1.0)

    c_base = hex_to_rgb(base_hex)
    c_light = hex_to_rgb(light_hex)
    c_dark = hex_to_rgb(dark_hex)
    col = blend_layer(np.broadcast_to(c_base, (*pos.shape[:-1], 3)).copy(), c_dark, dark_fac * 0.58)
    col = blend_layer(col, c_light, light_fac * 0.42)
    return np.clip(col, 0.0, 1.0)


def build_hair_mask(pos: np.ndarray) -> np.ndarray:
    """Precise 3D SDF isolation of voluminous curly hair vs red mask, ears & forehead."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    sx = x - XC

    r_head = np.sqrt((sx / 0.068) ** 2 + ((y - 1.040) / 0.064) ** 2 + ((z - 0.004) / 0.069) ** 2)

    forehead_cut = (
        1.084
        - 0.014 * smoothstep(0.016, 0.044, sx)
        + 0.004 * smoothstep(-0.012, -0.042, sx)
    )
    back_blend = smoothstep(0.00, -0.035, z)
    back_cut = 1.046 - 0.022 * smoothstep(0.015, 0.065, sx)
    y_cut = forehead_cut * (1.0 - back_blend) + back_cut * back_blend
    front_puff = smoothstep(0.078, 0.090, z) * smoothstep(1.066, 1.076, y)
    crown = np.maximum(smoothstep(y_cut - 0.0020, y_cut + 0.0020, y), front_puff)

    left_lock_r = np.hypot(sx / 0.072, (z - 0.002) / 0.073)
    left_lock = (
        smoothstep(0.042, 0.058, sx)
        * smoothstep(1.05, 1.16, left_lock_r)
        * smoothstep(0.968, 0.982, y)
    )
    left_cheek_curl = (
        smoothstep(0.026, 0.036, sx)
        * smoothstep(1.018, 1.032, y)
        * smoothstep(1.08, 1.18, r_head)
    )
    left_back_curl = (
        smoothstep(0.020, 0.032, sx)
        * smoothstep(-0.034, -0.048, z)
        * smoothstep(0.986, 0.996, y)
        * smoothstep(1.03, 1.15, r_head)
    )
    right_puff = smoothstep(-0.068, -0.078, sx) * smoothstep(1.054, 1.067, y)
    right_back_puff = (
        smoothstep(-0.048, -0.062, z)
        * smoothstep(1.036, 1.048, y)
        * smoothstep(1.04, 1.14, r_head)
    )

    in_head = smoothstep(0.965, 0.976, y)
    hair = in_head * np.maximum.reduce([crown, left_lock, left_cheek_curl, left_back_curl, right_puff, right_back_puff])

    face_protect = (
        smoothstep(0.036, 0.050, z)
        * smoothstep(1.082, 1.070, y)
        * smoothstep(1.13, 1.05, r_head)
        * smoothstep(0.054, 0.040, np.abs(sx))
    )
    ear_protect = (
        smoothstep(0.042, 0.052, np.abs(sx))
        * smoothstep(0.088, 0.076, np.abs(sx))
        * smoothstep(1.000, 1.012, y)
        * smoothstep(1.074, 1.062, y)
        * smoothstep(-0.055, -0.040, z)
        * smoothstep(0.030, 0.016, z)
    )
    hair = hair * (1.0 - np.maximum(face_protect, ear_protect))
    return np.clip(hair, 0.0, 1.0).astype(np.float32)


def build_arm_local(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unrotated right-arm & left-arm coordinates (undo of ±13° abduction)."""
    y = pos[..., 1]
    w = smoothstep(0.908, 0.812, y)
    pr_full = unrotate_point_z(pos, PIV_R, +ARM_DEG)
    pl_full = unrotate_point_z(pos, PIV_L, -ARM_DEG)
    pr = pos * (1.0 - w[..., None]) + pr_full * w[..., None]
    pl = pos * (1.0 - w[..., None]) + pl_full * w[..., None]
    return pr, pl


def make_albedo_preview(albedo: np.ndarray, pos: np.ndarray, nrm: np.ndarray, valid: np.ndarray, out_path: Path) -> None:
    """Render fast unlit 3D orthographic albedo preview sheet for rapid visual checking."""
    pts = pos[valid]
    col = np.clip(albedo[valid], 0.0, 1.0)
    nn = nrm[valid]

    def _font(sz: int = 12):
        p = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
        return ImageFont.truetype(p, size=sz) if Path(p).exists() else ImageFont.load_default()

    def _splat(p_sub, c_sub, ua, va, da, us, ds, bounds, w, h, title):
        hmin, hmax, vmin, vmax = bounds
        hv, vv, dv = us * p_sub[:, ua], p_sub[:, va], ds * p_sub[:, da]
        keep = (hv >= hmin) & (hv <= hmax) & (vv >= vmin) & (vv <= vmax)
        hv, vv, dv, cc = hv[keep], vv[keep], dv[keep], c_sub[keep]
        px = np.round((hv - hmin) / (hmax - hmin) * (w - 1)).astype(np.int32)
        py = np.round((vmax - vv) / (vmax - vmin) * (h - 1)).astype(np.int32)
        img = np.full((h, w, 3), 27, dtype=np.uint8)
        zbuf = np.full(h * w, -1e9, dtype=np.float32)
        order = np.argsort(dv)
        px, py, dv = px[order], py[order], dv[order]
        cu = (cc[order] * 255.0 + 0.5).astype(np.uint8)
        flat = img.reshape(-1, 3)
        for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            qx, qy = px + dx, py + dy
            ok = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
            idx = qy[ok] * w + qx[ok]
            dq = dv[ok]
            upd = dq >= zbuf[idx] - 1e-4
            iu = idx[upd]
            zbuf[iu] = dq[upd]
            flat[iu] = cu[ok][upd]
        im = Image.fromarray(img, "RGB")
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, w, 20], fill=(12, 14, 20))
        dr.text((6, 3), title, fill=(240, 245, 255), font=_font(12))
        return im

    fm = nn[:, 2] > -0.25
    bm = nn[:, 2] < 0.25

    panels = [
        _splat(pts, col, 0, 1, 2, +1, +1, (-0.28, 0.28, -0.01, 1.19), 420, 860, "FRONT (+Z)"),
        _splat(pts, col, 0, 1, 2, -1, -1, (-0.28, 0.28, -0.01, 1.19), 420, 860, "BACK (-Z)"),
        _splat(pts, col, 2, 1, 0, +1, -1, (-0.15, 0.16, -0.01, 1.19), 300, 860, "RIGHT (-X)"),
        _splat(pts, col, 2, 1, 0, -1, +1, (-0.16, 0.15, -0.01, 1.19), 300, 860, "LEFT (+X)"),
        _splat(pts[fm], col[fm], 0, 1, 2, +1, +1, (-0.10, 0.12, 0.94, 1.18), 430, 430, "FACE FRONT"),
        _splat(pts[fm], col[fm], 0, 1, 2, +1, +1, (-0.14, 0.13, 0.65, 0.96), 430, 430, "CHEST FRONT"),
        _splat(pts[bm], col[bm], 0, 1, 2, -1, -1, (-0.13, 0.14, 0.65, 0.96), 430, 430, "BACK TORSO"),
        _splat(pts, col, 0, 1, 2, +1, +1, (-0.13, 0.12, 0.00, 0.62), 430, 860, "DHOTI/LEGS FRONT"),
        _splat(pts, col, 0, 1, 2, -1, -1, (-0.12, 0.13, 0.00, 0.62), 430, 860, "DHOTI/LEGS BACK"),
        _splat(pts, col, 0, 1, 2, +1, +1, (-0.28, -0.10, 0.45, 0.90), 360, 700, "R ARM BRACER"),
        _splat(pts, col, 2, 1, 0, +1, -1, (-0.09, 0.09, 0.76, 0.92), 360, 360, "R SHOULDER MANDALA"),
        _splat(pts, col, 2, 1, 0, -1, +1, (-0.09, 0.09, 0.76, 0.92), 360, 360, "L SHOULDER MANDALA"),
    ]
    sheet = Image.new("RGB", (2200, 1740), (14, 16, 22))
    x = 4
    for p in panels[:4]:
        sheet.paste(p, (x, 4))
        x += p.width + 4
    sheet.paste(panels[9], (x, 4))
    sheet.paste(panels[10], (x + 364, 4))
    sheet.paste(panels[11], (x + 364, 368))
    sheet.paste(panels[4], (4, 872))
    sheet.paste(panels[5], (438, 872))
    sheet.paste(panels[6], (872, 872))
    sheet.paste(panels[7], (1306, 872))
    sheet.paste(panels[8], (1740, 872))
    sheet.save(out_path)
    print(f"[preview] Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true", help="Only save albedo_preview.png")
    parser.add_argument("--save-preview", action="store_true", help="Also save albedo_preview.png")
    args = parser.parse_args()

    t0 = time.monotonic()
    print("[paint] Loading Wave 1 watertight baked buffers...")
    b = load_baked(BAKED_DIR)
    pos = b["pos"]
    nrm = b["normal_low"]
    nrm_high_raw = b["normal_high"]
    rf_raw = b["relief_fine"]
    rm_raw = b["relief_med"]
    ao_raw = b["ao"]
    valid = b["valid"]

    H, W = valid.shape
    w_v = valid.astype(np.float32)

    # ---------------------------------------------------------------------
    # HEAL & SMOOTH NORMALS, AO, AND RELIEF (eliminates pitting / holes!)
    # ---------------------------------------------------------------------
    print("[paint] Healing negative/grazing normals (nrm_z < 0.35) & smoothing AO/relief...")
    n_clean_vec, n_med_rgb, n_strong_rgb, healed_n_cnt = heal_and_smooth_normals(nrm_high_raw, valid, z_min=0.35)
    ao_soft, ao_broad = heal_and_smooth_ao(ao_raw, valid)

    # UV-island-safe denoised relief (kills single-texel salt-and-pepper noise!)
    rf_s = _masked_gaussian_2d(rf_raw, w_v, sigma=1.15)
    rm_s = _masked_gaussian_2d(rm_raw, w_v, sigma=1.80)
    rm_macro = _masked_gaussian_2d(rm_raw, w_v, sigma=3.40)

    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    dx = x - XC
    sx = np.abs(dx)

    pr, pl = build_arm_local(pos)
    y_ru, z_ru = pr[..., 1], pr[..., 2]
    y_lu, z_lu = pl[..., 1], pl[..., 2]
    r_arm_body = smoothstep(-0.105, -0.125, x) * smoothstep(0.42, 0.45, y) * smoothstep(0.915, 0.895, y)
    l_arm_body = smoothstep(0.098, 0.118, x) * smoothstep(0.42, 0.45, y) * smoothstep(0.915, 0.895, y)
    r_arm_strict = smoothstep(-0.130, -0.145, x) * r_arm_body
    l_arm_strict = smoothstep(0.122, 0.137, x) * l_arm_body
    torso_only = 1.0 - np.maximum(r_arm_strict, l_arm_strict)

    # Clean denoised multi-scale relief cues (+ = raised ridge, - = recessed groove)
    rm_groove = smoothstep(-0.000008, -0.000042, rm_s)
    rm_macro_groove = smoothstep(-0.000010, -0.000048, rm_macro)
    rf_groove = smoothstep(-0.000004, -0.000016, rf_s)
    rm_ridge = smoothstep(0.000008, 0.000042, rm_s)
    rf_ridge = smoothstep(0.000004, 0.000016, rf_s)
    groove_clean = np.clip(0.65 * rm_groove + 0.35 * rf_groove, 0.0, 1.0)
    ridge_clean = np.clip(0.60 * rm_ridge + 0.40 * rf_ridge, 0.0, 1.0)
    # Clean narrow carved line detector for mandalas, hands & bracer carvings
    carve_groove = smoothstep(-0.000006, -0.000018, 0.55 * rf_s + 0.45 * rm_s)
    carve_ridge = smoothstep(0.000006, 0.000020, 0.55 * rf_s + 0.45 * rm_s)

    # =====================================================================
    # PALETTE (AgX-calibrated vivid Spider-Verse Pavitr Prabhakar)
    # =====================================================================
    C_VERMILION = hex_to_rgb("#BC210F")
    C_VERMILION_HI = hex_to_rgb("#DE3A18")
    C_VERMILION_DK = hex_to_rgb("#731007")
    C_MASK_RED = hex_to_rgb("#C42210")
    C_INDIGO_MASK = hex_to_rgb("#19144A")
    C_EYE_BORDER = hex_to_rgb("#0D1234")
    C_WHITE = hex_to_rgb("#F7F9FD")
    C_WHITE_PURE = hex_to_rgb("#FFFFFF")
    C_SKY_BLUE = hex_to_rgb("#4AB4FF")
    C_WHITE_SHADE = hex_to_rgb("#D4E1F2")
    C_PURPLE_HAND = hex_to_rgb("#31155F")
    C_PURPLE_DK = hex_to_rgb("#1B0B3B")
    C_NAVY_DHOTI = hex_to_rgb("#10215A")
    C_NAVY_UNDER = hex_to_rgb("#091338")
    C_NAVY_DK = hex_to_rgb("#060D28")
    C_NAVY_HI = hex_to_rgb("#213A8A")
    C_TEAL = hex_to_rgb("#1FC2CA")
    C_TEAL_DK = hex_to_rgb("#0A505E")
    C_GOLD = hex_to_rgb("#EAA91A")
    C_GOLD_HI = hex_to_rgb("#FFDA66")
    C_BRONZE = hex_to_rgb("#4D2A06")
    C_HAIR_BLK = hex_to_rgb("#06040A")
    C_HAIR_INDIGO = hex_to_rgb("#1E1148")
    C_HAIR_VIOLET = hex_to_rgb("#4B288E")
    C_MANDALA_BLUE = hex_to_rgb("#2F96EC")
    C_MANDALA_HI = hex_to_rgb("#72D0FF")
    C_LEATHER = hex_to_rgb("#88491E")
    C_LEATHER_DK = hex_to_rgb("#45210B")

    # =====================================================================
    # 3D PROCEDURAL MICRO-TEXTURES (subtle, crisp, silky — zero pitting!)
    # =====================================================================
    print("[paint] Generating subtle crisp 3D micro-textures...")
    plaid_kurta = build_woven_plaid(pos, nrm, "#2476BF", "#60BAFA", "#0D3A6A", freq=112.0)
    plaid_sash = build_woven_plaid(pos, nrm, "#2270B8", "#5BB4F6", "#0C3562", freq=104.0)
    plaid_legs = build_woven_plaid(pos, nrm, "#2A7EC8", "#68C0FA", "#103E72", freq=112.0)

    weave_h, weave_n = cloth_weave(pos, nrm, freq=220.0, warp_ratio=0.52, strength=0.14, valid_mask=valid)
    dhoti_h, dhoti_n = cloth_weave(pos, nrm, freq=175.0, warp_ratio=0.56, strength=0.18, valid_mask=valid)

    sole_roi = valid & (y < 0.025)
    metal_roi = valid & ((y < 0.145) | ((np.abs(x) > 0.115) & (y > 0.50) & (y < 0.83)) | ((y > 0.29) & (y < 0.52)))
    hair_roi = valid & (y > 0.955)

    _, metal_n = brushed_metal(pos, nrm, freq=240.0, stretch=14.0, axis=(0.0, 1.0, 0.0), seed=7, strength=0.18, valid_mask=metal_roi)
    leath_h, leath_n = leather_grain(pos, nrm, freq=120.0, seed=5, strength=0.28, valid_mask=sole_roi)

    hair_flow_pos = np.stack([x * 1.4, y * 0.50, z * 1.4], axis=-1)
    hair_strand_h = fbm_3d(hair_flow_pos, freq=155.0, octaves=3, seed=19, valid_mask=hair_roi)
    hair_n = height_to_normal(hair_strand_h, valid_mask=valid, strength=0.20)
    flat_n = height_to_normal(np.zeros((H, W), dtype=np.float32))

    # Base channels (silky satin-matte vermilion superhero suit, zero lumpy noise!)
    albedo = np.broadcast_to(C_VERMILION, (H, W, 3)).copy()
    albedo *= (0.985 + 0.030 * (weave_h - 0.5))[..., None]
    albedo = blend_layer(albedo, C_VERMILION_HI, smoothstep(0.35, 0.85, rm_ridge) * 0.10)
    albedo = blend_layer(albedo, C_VERMILION_DK, rm_macro_groove * 0.14)

    roughness = np.full((H, W), 0.54, dtype=np.float32)
    metallic = np.zeros((H, W), dtype=np.float32)
    emissive = np.zeros((H, W, 3), dtype=np.float32)
    base_n = n_strong_rgb.copy()
    detail_n = weave_n.copy()
    detail_str = np.full((H, W), 0.42, dtype=np.float32)
    ao_out = ao_broad.copy()

    def set_mat(
        mask: np.ndarray,
        rough_val: float | np.ndarray,
        metal_val: float | np.ndarray,
        dn: np.ndarray | None = None,
        bn: np.ndarray | None = None,
        d_str: float | np.ndarray | None = None,
    ):
        nonlocal roughness, metallic, detail_n, base_n, detail_str
        m = np.clip(mask, 0.0, 1.0)
        roughness = roughness * (1.0 - m) + rough_val * m
        metallic = metallic * (1.0 - m) + metal_val * m
        if dn is not None:
            detail_n = detail_n * (1.0 - m[..., None]) + dn * m[..., None]
        if bn is not None:
            base_n = base_n * (1.0 - m[..., None]) + bn * m[..., None]
        if d_str is not None:
            detail_str = detail_str * (1.0 - m) + d_str * m

    # =====================================================================
    # 1. MANDARIN COLLAR & BLUE PLAID CENTER KURTA STRIPE (Front & Back!)
    # =====================================================================
    print("[paint] Painting collar, kurta panels, chest spider & back emblem...")
    # Smooth mandarin collar curved cleanly along the sculpted neckline
    collar_top = 0.967 + 0.004 * smoothstep(0.015, 0.042, sx) + 0.002 * smoothstep(-0.01, 0.03, z)
    fb_k = smoothstep(-0.018, 0.018, z)
    # Single continuous smooth taper from waist (0.650) straight up to mandarin collar top (0.974)
    # — eliminates stair-step notches between collar and kurta!
    front_half_w = interp_curve_x(y, [
        (0.650, 0.0315),
        (0.690, 0.0335),
        (0.730, 0.0365),
        (0.770, 0.0390),
        (0.810, 0.0425),
        (0.850, 0.0465),
        (0.890, 0.0490),
        (0.920, 0.0485),
        (0.942, 0.0458),
        (0.958, 0.0425),
        (0.974, 0.0390),
    ])
    back_half_w = interp_curve_x(y, [
        (0.650, 0.0260),
        (0.720, 0.0300),
        (0.800, 0.0345),
        (0.870, 0.0380),
        (0.920, 0.0380),
        (0.944, 0.0370),
        (0.974, 0.0355),
    ])
    kurta_w = back_half_w * (1.0 - fb_k) + front_half_w * fb_k
    kurta_blue = (
        smoothstep(0.655, 0.660, y)
        * smoothstep(collar_top + 0.0009, collar_top - 0.0009, y)
        * aa_mask(sx - kurta_w, 0.0009)
    )
    front_seam_line = (
        fb_k
        * smoothstep(0.658, 0.664, y)
        * smoothstep(0.944, 0.934, y)
        * aa_mask(np.abs(sx - front_half_w) - 0.0014, 0.0006)
    )
    back_seam_line = (
        (1.0 - fb_k)
        * smoothstep(0.658, 0.664, y)
        * smoothstep(0.944, 0.934, y)
        * aa_mask(np.abs(sx - back_half_w) - 0.0014, 0.0006)
    )
    albedo = blend_layer(albedo, plaid_kurta, kurta_blue)
    albedo = blend_layer(albedo, C_TEAL_DK, np.maximum(front_seam_line, back_seam_line) * 0.80)
    set_mat(kurta_blue, 0.64, 0.0, weave_n, n_strong_rgb, 0.35)

    # Crisp sky-blue/teal piping along mandarin collar top edge
    collar_rim = (
        aa_mask(np.abs(y - (collar_top - 0.0013)) - 0.0011, 0.00045)
        * aa_mask(sx - kurta_w, 0.0010)
    )
    albedo = blend_layer(albedo, C_TEAL, collar_rim * 0.82)

    # Lift AO cleanly across entire lower neck & collar so zero dark speck appears!
    neck_clean_zone = smoothstep(0.915, 0.935, y) * smoothstep(0.992, 0.978, y) * aa_mask(sx - 0.062, 0.012)
    ao_out = ao_out * (1.0 - neck_clean_zone) + np.maximum(ao_out, 0.90) * neck_clean_zone
    base_n = base_n * (1.0 - neck_clean_zone[..., None]) + n_strong_rgb * neck_clean_zone[..., None]

    # Tailored crisp back yoke, wing, and curved torso seams (snapped to BACK SHADE)
    back_wing_d = sdf_polyline(sx, y, [(0.035, 0.870), (0.066, 0.860), (0.095, 0.848), (0.118, 0.835)])
    back_yoke_d = sdf_polyline(sx, y, [(0.036, 0.925), (0.072, 0.904), (0.108, 0.876)])
    back_side_d = sdf_polyline(sx, y, [(0.046, 0.665), (0.056, 0.740), (0.066, 0.820), (0.070, 0.858)])
    back_seam_piping = (
        smoothstep(-0.015, -0.035, z)
        * np.maximum.reduce([
            aa_mask(back_wing_d - 0.0014, 0.0007),
            aa_mask(back_yoke_d - 0.0013, 0.0007),
            aa_mask(back_side_d - 0.0012, 0.0007) * 0.65,
        ])
    )
    albedo = blend_layer(albedo, hex_to_rgb("#13467A"), np.clip(back_seam_piping, 0.0, 1.0) * 0.78)

    # Razor-sharp white & sky-blue geometric BACK SPIDER / LOTUS SPINE emblem
    in_back_t = smoothstep(-0.025, -0.045, z) * smoothstep(0.656, 0.664, y) * smoothstep(0.946, 0.935, y)
    back_spine_d = sdf_polyline_taper(sx, y, [
        (0.0, 0.942, 0.0022), (0.0, 0.875, 0.0028), (0.0, 0.810, 0.0028), (0.0, 0.660, 0.0024)
    ])
    back_diam_out = sdf_polygon_2d(sx, y, [
        (0.0, 0.876), (0.0125, 0.840), (0.0, 0.802)
    ])
    back_diam_in = sdf_polygon_2d(sx, y, [
        (0.0, 0.861), (0.0058, 0.840), (0.0, 0.818)
    ])
    back_chev_lo = sdf_polyline_taper(sx, y, [
        (0.006, 0.818, 0.0020), (0.019, 0.798, 0.0020), (0.014, 0.772, 0.0018), (0.008, 0.742, 0.0016),
    ])
    back_chev_hi = sdf_polyline_taper(sx, y, [
        (0.007, 0.858, 0.0019), (0.021, 0.872, 0.0020), (0.026, 0.892, 0.0016),
    ])
    back_solid = np.minimum.reduce([back_spine_d, back_diam_out, back_chev_lo, back_chev_hi])
    back_outline = in_back_t * aa_mask(back_solid - 0.0014, 0.0006) * (1.0 - aa_mask(back_solid, 0.0005))
    back_white = in_back_t * aa_mask(back_solid, 0.0006) * (1.0 - aa_mask(back_diam_in, 0.0005))
    back_sky_trim = in_back_t * aa_mask(np.abs(back_diam_in) - 0.0012, 0.0005)
    albedo = blend_layer(albedo, C_NAVY_DK, back_outline * 0.58)
    albedo = blend_layer(albedo, C_SKY_BLUE, back_sky_trim * 0.90)
    albedo = blend_layer(albedo, C_WHITE, back_white)
    set_mat(back_white, 0.36, 0.0, weave_n, n_strong_rgb, 0.14)
    ao_out = ao_out * (1.0 - back_white) + np.maximum(ao_out, 0.92) * back_white

    # =====================================================================
    # 2. RAZOR-SHARP WHITE & SKY-BLUE GEOMETRIC CHEST SPIDER + LOTUS
    #    (Snapped pixel-accurately to Wave 1 CHEST SPIDER SHADE!)
    # =====================================================================
    in_chest_f = smoothstep(0.025, 0.050, z) * smoothstep(0.654, 0.662, y) * smoothstep(0.942, 0.928, y)

    d_stem = sdf_polyline_taper(sx, y, [(0.0, 0.938, 0.0020), (0.0, 0.888, 0.0026), (0.0, 0.868, 0.0030)])
    lotus_outer = sdf_polygon_2d(sx, y, [
        (0.0, 0.878), (0.0065, 0.860), (0.0175, 0.844), (0.0125, 0.822), (0.0055, 0.806), (0.0, 0.802)
    ])
    lotus_inner = sdf_polygon_2d(sx, y, [
        (0.0, 0.864), (0.0102, 0.844), (0.0052, 0.824), (0.0, 0.818)
    ])
    d_flank_top = sdf_polyline_taper(sx, y, [
        (0.009, 0.824, 0.0029), (0.010, 0.800, 0.0027), (0.014, 0.785, 0.0023)
    ])
    d_flank_out = sdf_polyline_taper(sx, y, [
        (0.017, 0.840, 0.0021), (0.022, 0.814, 0.0025), (0.026, 0.790, 0.0023)
    ])
    body_outer = sdf_polygon_2d(sx, y, [
        (0.0, 0.806), (0.012, 0.794), (0.035, 0.774), (0.024, 0.752),
        (0.013, 0.728), (0.010, 0.692), (0.009, 0.655), (0.0, 0.655),
    ])
    body_inner = sdf_polygon_2d(sx, y, [
        (0.0, 0.788), (0.023, 0.768), (0.012, 0.742), (0.0036, 0.708), (0.0022, 0.655), (0.0, 0.655),
    ])
    # Exact Wave 1 outer wing tips measured at x=-0.0849..+0.0767 (sx=0.0808 @ y=0.775)!
    d_wing_upper = sdf_polyline_taper(sx, y, [
        (0.024, 0.796, 0.0038), (0.053, 0.786, 0.0042), (0.0805, 0.772, 0.0034),
    ])
    d_wing_lower = sdf_polyline_taper(sx, y, [
        (0.0805, 0.772, 0.0034), (0.062, 0.746, 0.0038), (0.042, 0.718, 0.0036),
        (0.028, 0.690, 0.0033), (0.022, 0.655, 0.0028),
    ])
    d_leg_mid = sdf_polyline_taper(sx, y, [
        (0.033, 0.772, 0.0033), (0.025, 0.746, 0.0033), (0.017, 0.716, 0.0029), (0.013, 0.655, 0.0025)
    ])

    white_solid = np.minimum.reduce([
        d_stem, lotus_outer, d_flank_top, d_flank_out, body_outer,
        d_wing_upper, d_wing_lower, d_leg_mid,
    ])
    cutouts = np.minimum(lotus_inner, body_inner)
    spider_outline = aa_mask(white_solid - 0.0016, 0.0006) * (1.0 - aa_mask(white_solid, 0.0005)) * in_chest_f
    spider_mask = aa_mask(white_solid, 0.0006) * (1.0 - aa_mask(cutouts, 0.0006)) * in_chest_f
    # Crisp sky-blue inner geometric accents inside lotus & abdomen diamond
    sky_accent = aa_mask(np.abs(cutouts) - 0.0013, 0.0005) * in_chest_f
    # Delicate center sky-blue diamond jewel at top of chest lotus
    chest_gem = in_chest_f * aa_mask(sdf_polygon_2d(sx, y, [(0.0, 0.855), (0.0045, 0.844), (0.0, 0.833)]), 0.0005)

    albedo = blend_layer(albedo, C_NAVY_DK, spider_outline * 0.60)
    albedo = blend_layer(albedo, C_SKY_BLUE, np.maximum(sky_accent, chest_gem) * 0.92)
    albedo = blend_layer(albedo, C_WHITE, spider_mask)
    set_mat(spider_mask, 0.36, 0.0, weave_n, n_strong_rgb, 0.14)
    ao_out = ao_out * (1.0 - spider_mask) + np.maximum(ao_out, 0.92) * spider_mask

    chest_seam_d = sdf_polyline(sx, y, [(0.049, 0.920), (0.086, 0.896), (0.116, 0.870)])
    chest_seam = in_chest_f * aa_mask(chest_seam_d - 0.0014, 0.0007)
    albedo = blend_layer(albedo, C_VERMILION_DK, chest_seam * 0.62)

    # =====================================================================
    # 3. SHOULDER MANDALAS (Clean denoised spiral + crisp sky-blue lotus halo!)
    # =====================================================================
    print("[paint] Painting crisp shoulder mandalas, gold cuffs, bracer, bangle & hands...")
    sh_cy, sh_cz = 0.860, 0.002
    r_sh_dist = np.hypot(y_ru - sh_cy, z_ru - sh_cz)
    l_sh_dist = np.hypot(y_lu - sh_cy, z_lu - sh_cz)
    r_sh_disk = r_arm_body * smoothstep(-0.16, -0.45, nrm[..., 0]) * aa_mask(r_sh_dist - 0.044, 0.0025)
    l_sh_disk = l_arm_body * smoothstep(0.16, 0.45, nrm[..., 0]) * aa_mask(l_sh_dist - 0.044, 0.0025)
    mandala_zone = np.maximum(r_sh_disk, l_sh_disk)

    # Clean denoised sculpted spiral relief (zero salt-and-pepper noise!)
    mandala_sculpt = mandala_zone * smoothstep(0.0000005, 0.000010, 0.50 * rf_s + 0.50 * rm_s)

    def _outer_lotus_ring(dy_s: np.ndarray, dz_s: np.ndarray) -> np.ndarray:
        rad = np.hypot(dy_s, dz_s)
        ang = np.arctan2(dy_s, dz_s)
        petal = 0.036 + 0.0048 * np.cos(6.0 * ang)
        outer = aa_mask(np.abs(rad - petal) - 0.0020, 0.0007) * smoothstep(0.025, 0.031, rad)
        inner = aa_mask(np.abs(rad - 0.027) - 0.0013, 0.0006) * smoothstep(0.022, 0.025, rad)
        return np.clip(np.maximum(outer, inner * 0.65), 0.0, 1.0)

    mandala_halo = np.maximum(
        r_sh_disk * _outer_lotus_ring(y_ru - sh_cy, z_ru - sh_cz),
        l_sh_disk * _outer_lotus_ring(y_lu - sh_cy, z_lu - sh_cz),
    )
    mandala_mask = np.clip(np.maximum(mandala_sculpt, mandala_halo * 0.85), 0.0, 1.0)
    mandala_col = blend_layer(np.broadcast_to(C_MANDALA_BLUE, (H, W, 3)).copy(), C_MANDALA_HI, carve_ridge * 0.36)
    albedo = blend_layer(albedo, mandala_col, mandala_mask)
    set_mat(mandala_mask, 0.48, 0.0, weave_n, n_strong_rgb, 0.18)

    # =====================================================================
    # 4. FOREARMS & HANDS (Silky Red -> Purple-Indigo + Clean Filigree Webs!)
    # =====================================================================
    hand_grad_r = r_arm_body * smoothstep(0.665, 0.565, y_ru - 0.25 * z_ru)
    hand_grad_l = l_arm_body * smoothstep(0.640, 0.540, y_lu - 0.25 * z_lu)
    hand_grad = np.maximum(hand_grad_r, hand_grad_l)
    finger_dk_r = r_arm_body * smoothstep(0.540, 0.470, y_ru)
    finger_dk_l = l_arm_body * smoothstep(0.540, 0.470, y_lu)
    hand_col = blend_layer(np.broadcast_to(C_PURPLE_HAND, (H, W, 3)).copy(), C_PURPLE_DK, np.maximum(finger_dk_r, finger_dk_l) * 0.46)
    albedo = blend_layer(albedo, hand_col, hand_grad)
    set_mat(hand_grad, 0.54, 0.0, weave_n, n_strong_rgb, 0.20)

    # Clean upper forearm crimson-indigo filigree webs (denoised!)
    y_arm_u = np.where(x < 0.0, y_ru, y_lu)
    arm_web_upper = (r_arm_body + l_arm_body) * smoothstep(0.625, 0.645, y_arm_u) * (1.0 - hand_grad) * smoothstep(0.774, 0.758, y_arm_u)
    albedo = blend_layer(
        albedo,
        C_PURPLE_DK,
        np.clip(arm_web_upper, 0.0, 1.0) * np.clip(0.55 * rm_groove + 0.45 * carve_groove, 0.0, 1.0) * 0.72,
    )
    # Clean vermilion web/henna filigree across purple hands/fingers
    hand_zone = np.maximum(
        r_arm_body * smoothstep(0.555, 0.535, y_ru - 0.45 * z_ru),
        l_arm_body * smoothstep(0.538, 0.520, y_lu - 0.45 * z_lu),
    )
    albedo = blend_layer(albedo, C_VERMILION_HI, hand_zone * np.maximum(carve_ridge * 0.85, carve_groove * 0.30) * 0.88)

    # =====================================================================
    # 5. GLEAMING ANISOTROPIC METALLIC GOLD JEWELRY (ZERO SPECKLE!)
    # =====================================================================
    def gold_shader(mask_val: np.ndarray, cavity_gain: float = 0.85, fine_weight: float = 0.38):
        nonlocal albedo, ao_out
        # Strictly denoised macro/medium carving response -> crisp antique bronze without speckle!
        rf_t = smoothstep(-0.000004, -0.000018, rf_s)
        tarnish = np.clip(cavity_gain * (0.62 * rm_groove + fine_weight * rf_t + 0.25 * smoothstep(0.64, 0.24, ao_soft)), 0.0, 1.0)
        tarnish = smoothstep(0.32, 0.88, tarnish)
        shine = np.clip(0.60 * rm_ridge + 0.40 * smoothstep(0.000004, 0.000016, rf_s), 0.0, 1.0)
        g_col = blend_layer(np.broadcast_to(C_GOLD, (H, W, 3)).copy(), C_GOLD_HI, shine * 0.48)
        g_col = blend_layer(g_col, C_BRONZE, tarnish * 0.82)
        albedo = blend_layer(albedo, g_col, mask_val)
        r_g = 0.21 + 0.22 * tarnish - 0.03 * shine
        m_g = 0.94 - 0.20 * tarnish
        set_mat(mask_val, r_g, m_g, metal_n, n_strong_rgb, 0.26)
        # Keep gold AO crisp & luminous (no dark pinholes)
        ao_out = ao_out * (1.0 - mask_val) + np.maximum(ao_out, 0.78) * mask_val

    # A) 3-Ring Gold Bicep Armbands
    r_band_y = y_ru + 0.07 * z_ru
    l_band_y = y_lu + 0.07 * z_lu
    r_armband = r_arm_strict * smoothstep(0.778, 0.782, r_band_y) * smoothstep(0.813, 0.809, r_band_y)
    l_armband = l_arm_strict * smoothstep(0.778, 0.782, l_band_y) * smoothstep(0.813, 0.809, l_band_y)
    gold_shader(np.maximum(r_armband, l_armband), cavity_gain=0.92, fine_weight=0.35)

    # B) Right Carved Gold Bracer (-X) — let the razor-crisp sculpted diamond lattice gleam!
    yr_t = y_ru - 0.45 * z_ru
    r_bracer = r_arm_strict * smoothstep(0.541, 0.545, yr_t) * smoothstep(0.631, 0.627, yr_t)
    gold_shader(r_bracer, cavity_gain=1.08, fine_weight=0.45)

    # Clean sculpted thin horizontal band framing edges on bracer (no clashing fake diamonds!)
    br_rim_top = r_bracer * aa_mask(np.abs(yr_t - 0.623) - 0.0014, 0.0006)
    br_rim_bot = r_bracer * aa_mask(np.abs(yr_t - 0.550) - 0.0014, 0.0006)
    albedo = blend_layer(albedo, C_BRONZE, np.maximum(br_rim_top, br_rim_bot) * 0.62)

    # C) Left Gold Wrist Bangle (+X)
    yl_t = y_lu - 0.45 * z_lu
    l_bangle = l_arm_strict * smoothstep(0.526, 0.531, yl_t) * smoothstep(0.558, 0.553, yl_t)
    gold_shader(l_bangle, cavity_gain=0.98, fine_weight=0.40)

    # D) Gold Sculpted Anklets on BOTH legs (y in [0.056, 0.129])
    anklet_mask = np.clip(smoothstep(0.055, 0.059, y) * smoothstep(0.130, 0.126, y), 0.0, 1.0)
    anklet_mask *= (1.0 - smoothstep(0.025, 0.040, z) * smoothstep(0.068, 0.056, y))
    gold_shader(anklet_mask, cavity_gain=0.98, fine_weight=0.40)
    ank_mid_band = anklet_mask * smoothstep(0.097, 0.101, y) * smoothstep(0.114, 0.110, y) * (0.35 + 0.65 * groove_clean)
    albedo = blend_layer(albedo, C_BRONZE, ank_mid_band * 0.42)

    # =====================================================================
    # 6. SILKY ROYAL-NAVY DHOTI + RAZOR-SHARP GOLD/TEAL CURVED HEMS!
    # =====================================================================
    print("[paint] Painting waist sash, front flap, silky navy dhoti & embroidered hems...")
    hem_front_y = interp_curve_x(sx, [
        (0.000, 0.510),
        (0.025, 0.488),
        (0.040, 0.448),
        (0.055, 0.402),
        (0.070, 0.358),
        (0.085, 0.334),
        (0.100, 0.314),
        (0.130, 0.309),
    ])
    hem_back_y = interp_curve_x(sx, [
        (0.000, 0.478),
        (0.015, 0.464),
        (0.030, 0.428),
        (0.050, 0.378),
        (0.070, 0.332),
        (0.088, 0.315),
        (0.105, 0.306),
        (0.130, 0.305),
    ])
    fb_w = smoothstep(-0.025, 0.025, z)
    hem_y = hem_back_y * (1.0 - fb_w) + hem_front_y * fb_w

    dhoti_all = torso_only * smoothstep(0.304, 0.310, y) * smoothstep(0.600, 0.592, y)
    under_drape = smoothstep(hem_y + 0.002, hem_y - 0.008, y)
    base_dhoti = blend_layer(np.broadcast_to(C_NAVY_DHOTI, (H, W, 3)).copy(), C_NAVY_UNDER, under_drape * 0.85)
    dhoti_col = blend_layer(base_dhoti, C_NAVY_DK, np.clip(0.38 * rm_macro_groove + 0.38 * smoothstep(0.82, 0.25, ao_broad), 0.0, 1.0))
    dhoti_col = blend_layer(dhoti_col, C_NAVY_HI, smoothstep(0.3, 0.9, rm_ridge) * 0.22 * (1.0 - under_drape * 0.5))
    dhoti_col *= (0.97 + 0.06 * dhoti_h)[..., None]
    albedo = blend_layer(albedo, dhoti_col, dhoti_all)
    set_mat(dhoti_all, 0.68, 0.0, dhoti_n, n_strong_rgb, 0.35)

    # Razor-sharp embroidered GOLD + TEAL-CYAN curved hem border!
    d_hem = y - hem_y
    hem_band_zone = (
        torso_only
        * smoothstep(-0.0025, 0.001, d_hem)
        * smoothstep(0.024, 0.019, d_hem)
        * smoothstep(0.515, 0.495, y)
    )
    u_hem = sx * 210.0 + z * 195.0
    v_hem = (d_hem - 0.009) * 320.0
    chev = np.abs(np.mod(u_hem, 2.0) - 1.0)
    diamond_emb = smoothstep(0.14, -0.02, np.abs(v_hem) + chev * 0.9 - 1.02)

    gold_hem = hem_band_zone * np.clip(
        np.maximum(
            smoothstep(0.0118, 0.0094, d_hem) * smoothstep(-0.002, 0.001, d_hem),
            diamond_emb * smoothstep(0.0178, 0.0150, d_hem) * smoothstep(0.002, 0.0045, d_hem),
        ),
        0.0,
        1.0,
    )
    teal_hem = hem_band_zone * smoothstep(0.0094, 0.0112, d_hem) * smoothstep(0.0202, 0.0178, d_hem)
    albedo = blend_layer(albedo, C_TEAL, teal_hem * (1.0 - gold_hem * 0.80))
    set_mat(teal_hem * (1.0 - gold_hem), 0.48, 0.06, dhoti_n, n_strong_rgb, 0.25)
    gold_shader(gold_hem, cavity_gain=0.65, fine_weight=0.20)

    inner_bot_gold = dhoti_all * under_drape * smoothstep(0.304, 0.307, y) * smoothstep(0.315, 0.312, y)
    gold_shader(inner_bot_gold, cavity_gain=0.60, fine_weight=0.20)

    # =====================================================================
    # 7. WAIST SASH & HANGING FRONT FLAP (Crisp Clean Cerulean Woven Plaid!)
    # =====================================================================
    sash_mask = torso_only * smoothstep(0.588, 0.594, y) * smoothstep(0.663, 0.657, y)
    flap_half_w = 0.0424
    flap_mask = (
        torso_only
        * smoothstep(0.054, 0.060, z)
        * smoothstep(0.254, 0.259, y)
        * smoothstep(0.598, 0.592, y)
        * aa_mask(sx - flap_half_w, 0.0012)
    )
    sash_all = np.clip(np.maximum(sash_mask, flap_mask), 0.0, 1.0)
    sash_pleat_dk = np.clip(0.36 * rm_macro_groove + 0.36 * smoothstep(0.84, 0.32, ao_broad), 0.0, 1.0)
    sash_col = blend_layer(plaid_sash, hex_to_rgb("#0E305E"), sash_pleat_dk * 0.46)
    albedo = blend_layer(albedo, sash_col, sash_all)
    set_mat(sash_all, 0.66, 0.0, weave_n, n_strong_rgb, 0.32)

    flap_border = flap_mask * smoothstep(0.268, 0.260, y) * smoothstep(0.254, 0.257, y)
    albedo = blend_layer(albedo, hex_to_rgb("#0E3668"), flap_border * 0.68)

    # Lift AO cleanly across the occluded front-waist double-wall pocket (`#71`)
    waist_pocket_fix = torso_only * smoothstep(0.50, 0.53, y) * smoothstep(0.60, 0.57, y) * smoothstep(0.04, 0.06, z) * aa_mask(sx - 0.048, 0.01)
    ao_out = ao_out * (1.0 - waist_pocket_fix) + np.maximum(ao_out, 0.78) * waist_pocket_fix

    # =====================================================================
    # 8. LOWER LEGS (Clean Blue Plaid + Vermilion Shin Armor + Teal/Gold Trim!)
    # =====================================================================
    print("[paint] Painting lower legs, shin armor panels & webbed feet/sandals...")
    calf_mask = (1.0 - dhoti_all) * (1.0 - flap_mask) * smoothstep(0.312, 0.304, y) * smoothstep(0.011, 0.015, y) * (1.0 - anklet_mask)
    albedo = blend_layer(albedo, plaid_legs, calf_mask)
    set_mat(calf_mask, 0.62, 0.0, weave_n, n_strong_rgb, 0.32)

    leg_cx = np.where(dx < 0.0, XC - 0.064, XC + 0.064)
    leg_lx = (x - leg_cx) * np.where(dx < 0.0, -1.0, 1.0)
    leg_lz = z + 0.014

    shin_front_edge = 0.010 - 0.005 * smoothstep(0.285, 0.308, y)
    shin_y_lo = 0.162
    shin_y_hi = 0.310
    in_shin_panel = (
        calf_mask
        * smoothstep(shin_front_edge - 0.0014, shin_front_edge + 0.0014, leg_lx)
        * smoothstep(shin_y_lo - 0.0014, shin_y_lo + 0.0014, y)
        * smoothstep(shin_y_hi + 0.0016, shin_y_hi - 0.0016, y)
        * smoothstep(-0.048, -0.038, leg_lz)
    )
    d_shin_x = leg_lx - shin_front_edge
    d_shin_y_lo = y - shin_y_lo
    d_shin_back = leg_lz - (-0.042)
    shin_edge_line = calf_mask * smoothstep(shin_y_lo - 0.006, shin_y_lo - 0.001, y) * smoothstep(shin_y_hi + 0.004, shin_y_hi - 0.004, y) * (
        np.maximum.reduce([
            aa_mask(np.abs(d_shin_x) - 0.0024, 0.0006) * smoothstep(-0.045, -0.035, leg_lz),
            aa_mask(np.abs(d_shin_y_lo) - 0.0024, 0.0006) * smoothstep(shin_front_edge - 0.004, shin_front_edge + 0.002, leg_lx),
            aa_mask(np.abs(d_shin_back) - 0.0024, 0.0006) * smoothstep(shin_front_edge - 0.004, shin_front_edge + 0.004, leg_lx),
        ])
    )
    shin_gold_line = calf_mask * smoothstep(shin_y_lo - 0.006, shin_y_lo - 0.001, y) * smoothstep(shin_y_hi + 0.004, shin_y_hi - 0.004, y) * (
        np.maximum.reduce([
            aa_mask(np.abs(d_shin_x - 0.0036) - 0.0010, 0.0005) * smoothstep(-0.045, -0.035, leg_lz),
            aa_mask(np.abs(d_shin_y_lo - 0.0036) - 0.0010, 0.0005) * smoothstep(shin_front_edge - 0.004, shin_front_edge + 0.002, leg_lx),
            aa_mask(np.abs(d_shin_back - 0.0036) - 0.0010, 0.0005) * smoothstep(shin_front_edge - 0.004, shin_front_edge + 0.004, leg_lx),
        ])
    )
    shin_red_col = blend_layer(np.broadcast_to(C_VERMILION, (H, W, 3)).copy(), C_VERMILION_DK, rm_macro_groove * 0.16)
    albedo = blend_layer(albedo, shin_red_col, in_shin_panel)
    set_mat(in_shin_panel, 0.54, 0.0, weave_n, n_strong_rgb, 0.34)
    albedo = blend_layer(albedo, C_TEAL, shin_edge_line * 0.96)
    set_mat(shin_edge_line, 0.44, 0.06, weave_n, n_strong_rgb, 0.20)
    gold_shader(shin_gold_line, cavity_gain=0.55, fine_weight=0.18)

    # Feet: clean purple-indigo webbed/henna overlay over blue plaid instep (y < 0.056)
    foot_zone = smoothstep(0.058, 0.052, y) * smoothstep(0.011, 0.014, y)
    foot_purple_band = foot_zone * np.clip(
        np.maximum.reduce([
            smoothstep(0.056, 0.072, z),
            smoothstep(-0.018, -0.032, z),
            aa_mask(np.abs(y - 0.019) - 0.0045, 0.0016),
            carve_ridge * 0.80,
        ]),
        0.0,
        1.0,
    )
    foot_red_trim = foot_zone * carve_groove * 0.65
    albedo = blend_layer(albedo, C_PURPLE_HAND, foot_purple_band * 0.92)
    albedo = blend_layer(albedo, C_VERMILION_HI, foot_red_trim * 0.78)
    set_mat(foot_purple_band, 0.56, 0.0, weave_n, n_strong_rgb, 0.25)

    sole_mask = smoothstep(0.0138, 0.0108, y)
    sole_edge_dk = sole_mask * smoothstep(0.006, 0.012, y)
    sole_col = blend_layer(np.broadcast_to(C_LEATHER, (H, W, 3)).copy(), C_LEATHER_DK, sole_edge_dk * 0.48 + (1.0 - leath_h) * 0.18)
    albedo = blend_layer(albedo, sole_col, sole_mask)
    set_mat(sole_mask, 0.54, 0.0, leath_n, n_strong_rgb, 0.30)

    # =====================================================================
    # 9. FACE MASK (Silky Vermilion, Tight Indigo Chin, Razor Eyes & Webs!)
    # =====================================================================
    print("[paint] Painting razor-sharp face mask, solid white eyes, flourishes & curly hair...")
    in_face_z = smoothstep(-0.01, 0.025, z)
    in_head = smoothstep(0.958, 0.968, y)

    mask_head = smoothstep(0.962, 0.968, y)
    mask_red_col = blend_layer(np.broadcast_to(C_MASK_RED, (H, W, 3)).copy(), C_VERMILION_HI, rm_ridge * 0.08)
    albedo = blend_layer(albedo, mask_red_col, mask_head)
    set_mat(mask_head, 0.54, 0.0, weave_n, n_strong_rgb, 0.30)

    # Tightened sculpted indigo chin/mouth mask (matched cleanly to Wave 1 FACE+COLLAR SHADE!)
    chin_poly = sdf_polygon_2d(sx, y, [
        (0.0, 1.028), (0.0105, 1.023), (0.0195, 1.010), (0.0225, 0.995),
        (0.0205, 0.978), (0.0175, 0.962), (0.0, 0.962),
    ])
    chin_mask = in_head * smoothstep(0.012, 0.032, z) * aa_mask(chin_poly, 0.0011)
    chin_col = blend_layer(
        np.broadcast_to(C_INDIGO_MASK, (H, W, 3)).copy(),
        C_PURPLE_HAND,
        smoothstep(1.010, 0.975, y) * 0.42,
    )
    albedo = blend_layer(albedo, chin_col, chin_mask)
    set_mat(chin_mask, 0.56, 0.0, weave_n, n_strong_rgb, 0.25)

    # Subtle clean dark-crimson web lines on upper mask (denoised sculpted grooves — zero blotches!)
    albedo = blend_layer(albedo, hex_to_rgb("#6E0D08"), mask_head * (1.0 - chin_mask) * in_face_z * carve_groove * 0.45)

    # Razor-sharp radial + concentric vermilion spiderweb on indigo mouth/chin mask!
    ang_ch = np.arctan2(y - 1.027, sx + 1e-6)
    rad_ch = np.hypot(sx, y - 1.027)
    web_rad = aa_mask(np.abs(np.sin(ang_ch * 5.0)) - 0.065, 0.030) * smoothstep(0.004, 0.009, rad_ch)
    web_ring = aa_mask(np.abs(np.mod(rad_ch, 0.0125) - 0.0062) - 0.0008, 0.0004) * smoothstep(0.008, 0.013, rad_ch)
    chin_web_clean = np.maximum(web_rad, web_ring) * 0.86
    albedo = blend_layer(albedo, C_VERMILION_HI, chin_mask * chin_web_clean)

    # Expressive sweeping eyes locked to Wave 1 FACE+COLLAR SHADE (100% solid white!)
    eye_border_poly = sdf_polygon_2d(sx, y, [
        (0.0065, 1.031), (0.014, 1.021), (0.028, 1.020), (0.043, 1.029),
        (0.052, 1.045), (0.053, 1.062), (0.042, 1.069), (0.026, 1.062), (0.0135, 1.047),
    ])
    eye_border_mask = in_head * smoothstep(0.018, 0.036, z) * aa_mask(eye_border_poly, 0.0009)

    eye_white_poly = sdf_polygon_2d(sx, y, [
        (0.0110, 1.033), (0.0180, 1.0260), (0.0305, 1.0272), (0.0422, 1.036),
        (0.0472, 1.0502), (0.0432, 1.0572), (0.0295, 1.0525), (0.0178, 1.0425),
    ])
    eye_white_mask = in_head * smoothstep(0.022, 0.038, z) * aa_mask(eye_white_poly, 0.0007)
    # Guarantee 0 interior holes inside white eye mask
    eye_solid_bin = ndimage.binary_fill_holes(eye_white_mask > 0.5)
    eye_white_mask = np.where(eye_solid_bin & (eye_white_mask < 0.99), 1.0, eye_white_mask).astype(np.float32)

    cheek_flourish_d = sdf_polyline_taper(sx, y, [
        (0.017, 1.018, 0.0021), (0.028, 1.009, 0.0031), (0.041, 1.011, 0.0029),
        (0.051, 1.023, 0.0021), (0.055, 1.039, 0.0010),
    ])
    brow_flourish_d = sdf_polyline_taper(sx, y, [
        (0.0155, 1.054, 0.0011), (0.027, 1.066, 0.0023), (0.042, 1.073, 0.0021), (0.052, 1.068, 0.0010),
    ])
    flourish_mask = in_head * smoothstep(0.012, 0.028, z) * aa_mask(np.minimum(cheek_flourish_d, brow_flourish_d), 0.0007)

    bindi_d = sdf_polygon_2d(sx, y, [(0.0, 1.070), (0.0052, 1.059), (0.0, 1.048)])
    bindi_mask = in_head * smoothstep(0.050, 0.062, z) * aa_mask(bindi_d, 0.0006)

    albedo = blend_layer(albedo, C_EYE_BORDER, eye_border_mask)
    set_mat(eye_border_mask, 0.36, 0.04, flat_n, n_strong_rgb, 0.05)
    fb_mask = np.maximum(flourish_mask, bindi_mask)
    albedo = blend_layer(albedo, C_WHITE_PURE, fb_mask)
    set_mat(fb_mask, 0.30, 0.0, flat_n, n_strong_rgb, 0.05)
    albedo = blend_layer(albedo, C_WHITE_PURE, eye_white_mask)
    set_mat(eye_white_mask, 0.18, 0.0, flat_n, flat_n, 0.0)
    # Force pure flat AO=1.0 on eyes, bindi, and flourishes so zero shading specks enter lenses!
    ao_out = ao_out * (1.0 - np.maximum(eye_white_mask, fb_mask)) + np.maximum(eye_white_mask, fb_mask)
    ao_out = ao_out * (1.0 - eye_border_mask) + np.maximum(ao_out, 0.85) * eye_border_mask

    emissive = blend_layer(emissive, hex_to_rgb("#EAF2FF"), eye_white_mask * 0.45)
    emissive = blend_layer(emissive, hex_to_rgb("#FFF6EA"), bindi_mask * 0.10)

    # =====================================================================
    # 10. VOLUMINOUS SMOOTH DARK CURLS (zero pitting, zero white dots!)
    # =====================================================================
    hair_mask = build_hair_mask(pos)
    curl_hi = np.clip(0.55 * rm_ridge + 0.25 * smoothstep(0.45, 0.92, nrm[..., 1]), 0.0, 1.0)
    curl_crest = smoothstep(0.48, 0.88, curl_hi)
    curl_deep = np.clip(smoothstep(0.72, 0.26, ao_broad) + 0.35 * rm_macro_groove, 0.0, 1.0)
    hair_col = blend_layer(
        np.broadcast_to(C_HAIR_BLK, (H, W, 3)).copy(),
        C_HAIR_INDIGO,
        smoothstep(0.32, 0.82, curl_hi) * (1.0 - curl_deep * 0.55) * 0.72,
    )
    hair_col = blend_layer(hair_col, C_HAIR_VIOLET, curl_crest * (1.0 - curl_deep * 0.65) * 0.48)
    hair_col *= (0.92 + 0.14 * hair_strand_h)[..., None]

    albedo = blend_layer(albedo, hair_col, hair_mask)
    # Velvety silky-satin sheen (zero specular seam streaks or white dots!)
    hair_rough = 0.80 - 0.22 * curl_crest + 0.06 * curl_deep
    hair_metal = 0.06 + 0.07 * curl_crest - 0.03 * curl_deep
    set_mat(hair_mask, np.clip(hair_rough, 0.56, 0.86), np.clip(hair_metal, 0.02, 0.13), hair_n, n_strong_rgb, 0.26)
    emissive *= (1.0 - hair_mask[..., None])

    # Gentle clean broad AO shading on albedo (protecting pure white eyes & emblems!)
    white_keep = np.clip(np.maximum.reduce([eye_white_mask, bindi_mask, flourish_mask, spider_mask, back_white]), 0.0, 1.0)
    soft_alb_ao = 0.88 + 0.12 * np.clip(ao_out, 0.0, 1.0)
    soft_alb_ao = soft_alb_ao * (1.0 - white_keep) + white_keep
    albedo = np.clip(albedo * soft_alb_ao[..., None], 0.0, 1.0)

    print("[paint] Combining smooth healed normals + subtle micro-detail via RNM...")
    # Vectorized per-pixel RNM blend weight via `detail_str`
    nd_vec = decode_normal_map(detail_n)
    nd_scaled = nd_vec.copy()
    nd_scaled[..., 0] *= detail_str
    nd_scaled[..., 1] *= detail_str
    nd_scaled = _normalize_vecs(nd_scaled)
    final_normal = rnm_combine(base_n, encode_normal_map(nd_scaled), strength=1.0, encoded=True)

    # Final safety clamp: guarantee zero negative/grazing normals anywhere in valid UV space
    fn_vec = decode_normal_map(final_normal)
    fn_vec[..., 2] = np.maximum(fn_vec[..., 2], 0.45)
    fn_vec = _normalize_vecs(fn_vec)
    final_normal = encode_normal_map(fn_vec)

    # Emissive pinhole hygiene (zero valid holes inside white lens emissions!)
    em_bin = ndimage.binary_fill_holes((emissive.max(-1) > 0.05) & valid)
    em_holes = int((em_bin & (~((emissive.max(-1) > 0.05))) & valid).sum())

    m_gold = metallic[valid] > 0.5
    fn_z_valid = fn_vec[valid, 2]
    print(
        f"[paint] Valid={valid.sum():,} | HealedBadN={healed_n_cnt:,} | OutNrmZ(min/mean)={fn_z_valid.min():.3f}/{fn_z_valid.mean():.4f} | "
        f"Gold={m_gold.mean()*100:.1f}% | Hair={hair_mask[valid].mean()*100:.1f}% | "
        f"Dhoti={dhoti_all[valid].mean()*100:.1f}% | Sash={sash_all[valid].mean()*100:.1f}% | "
        f"EyeEm={((emissive[valid].max(-1)>0.05).sum()):,}px (holes={em_holes})"
    )

    if args.preview_only or args.save_preview:
        make_albedo_preview(albedo, pos, nrm, valid, OUT_DIR / "albedo_preview.png")

    if not args.preview_only:
        print(f"[paint] Saving PBR maps to {MAPS_DIR} (tight 3px emissive dilation)...")
        save_pbr_maps(
            MAPS_DIR,
            albedo_rgb=albedo,
            ao=ao_out,
            roughness=roughness,
            metallic=metallic,
            normal_rgb=final_normal,
            valid_mask=valid,
            emissive_rgb=None,
            dilate_px=16,
            ao_lift=0.45,
        )
        # Tight 3 px dilation strictly for emissive.png (zero WebGL mipmap halo!)
        em_clamped = np.clip(emissive, 0.0, 1.0)
        em_dilated = dilate_uv_map(em_clamped, valid, pixels=3, fill_value=(0.0, 0.0, 0.0))
        em_path = MAPS_DIR / "emissive.png"
        Image.fromarray((np.clip(em_dilated, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(em_path)

        em_nonzero = em_dilated.max(-1) > 0.01
        em_v = (em_nonzero & valid).sum()
        em_g = (em_nonzero & (~valid)).sum()
        dists = ndimage.distance_transform_edt(~(em_nonzero & valid))
        max_g_dist = float(dists[em_nonzero & (~valid)].max()) if em_g > 0 else 0.0
        print(f"[paint] Emissive saved: valid_px={em_v:,}, gutter_px={em_g:,}, max_gutter_dist={max_g_dist:.2f}px")

    print(f"[paint] Done in {time.monotonic() - t0:.2f}s")


if __name__ == "__main__":
    main()
