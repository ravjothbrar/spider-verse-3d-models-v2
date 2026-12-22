#!/usr/bin/env python3
"""AAA PBR texture painter v4 for Spider-Man 2099 (Miguel O'Hara) on Wave 1 watertight bake.

Upgrades over v3 for >= 9.5/10 smooth & sharp finish:
- Re-solved exact head symmetry frame (yaw=-3.0 deg, cx=+0.0110) and chest symmetry
  frame (yaw=28.0 deg, cx=+0.0180) directly from Wave 1 baked relief (85,000 tris,
  wt=True, bnd=0, nm=0, comps=1).
- Re-traced sculpted Day-of-the-Dead skull-spider chest emblem, mask eye/fang/brow
  markings, curved right-shin U-chevron, left-shin V-chevron (apex +62 deg vs v3 +44 deg),
  right-hand finger webbing, forearm straps, and watch band directly against Wave 1 relief.
- Eliminated scan ripples/pits/holes look: heal all normal_high texels with nrm_z < 0.85,
  two-stage valid-masked Gaussian smoothing (sigma=2.2 then 4.0), ultra-gentle anatomy
  blend (0.07 suit / 0.04 blades), isolated dark AO pit healing + ao_lift=0.34,
  output normal nrm_z < 0 = 0.00%.
- Sleek subtle uniform satin nanotech weave (rough 0.36-0.44, cloth_weave 0.045,
  hairline circuit traces 0.18 albedo / 0.06 normal etch).
- Razor-sharp SDF anti-aliasing (0.00058 m), deep vivid ruby-crimson emblems/blades with
  subtle controlled emissive (1.5x strength), crisp brushed-silver wrist watch with razor
  cyan LED slit, and TIGHT 2 px emissive UV dilation (zero WebGL mipmap halo!).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

PIPELINE = Path("/home/antigravity/spider_pipeline")
sys.path.insert(0, str(PIPELINE / "lib"))

from paint_utils import (
    _eval_triplanar,
    _hash3,
    blend_layer,
    brushed_metal,
    cloth_weave,
    curvature_from_normals,
    decode_normal_map,
    dilate_uv_map,
    encode_normal_map,
    fbm_3d,
    height_to_normal,
    hex_to_rgb,
    load_baked,
    rnm_combine,
    save_pbr_maps,
    sdf_polygon_2d,
    smoothstep,
)

BAKED_DIR = PIPELINE / "baked" / "spiderman_2099"
OUT_DIR = PIPELINE / "chars" / "spiderman_2099"


def masked_gaussian(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    w = mask.astype(np.float32)
    denom = np.maximum(ndimage.gaussian_filter(w, sigma=sigma), 1e-6)
    if arr.ndim == 2:
        num = ndimage.gaussian_filter(arr.astype(np.float32) * w, sigma=sigma)
        return (num / denom).astype(np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[-1]):
        num = ndimage.gaussian_filter(arr[..., c].astype(np.float32) * w, sigma=sigma)
        out[..., c] = num / denom
    return out


def clean_normal_high(normal_high_rgb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Two-stage healing & smoothing: zero negative/grazing normals and scan ripples."""
    n = decode_normal_map(normal_high_rgb)
    finite = np.isfinite(n).all(axis=-1)
    flat = np.zeros_like(n)
    flat[..., 2] = 1.0

    # Stage 1: discard all negative, grazing, or outlier scan pixels (< 0.85)
    bad1 = (~valid) | (~finite) | (n[..., 2] < 0.85)
    good1 = valid & (~bad1)
    n1 = np.where(bad1[..., None], flat, n)
    s1 = masked_gaussian(n1, good1, sigma=2.2)
    norm1 = np.linalg.norm(s1, axis=-1, keepdims=True)
    s1 = np.where(norm1 > 1e-4, s1 / np.maximum(norm1, 1e-6), flat)

    # Stage 2: reject residual high-slope chatter and smooth broadly for silky finish
    bad2 = (~valid) | (s1[..., 2] < 0.90)
    good2 = valid & (~bad2)
    n2 = np.where(bad2[..., None], flat, s1)
    s2 = masked_gaussian(n2, good2, sigma=4.2)
    # Clamp Z strictly positive & gentle so broad musculature stays sleek & pit-free
    s2[..., 2] = np.maximum(s2[..., 2], 0.72)
    norm2 = np.linalg.norm(s2, axis=-1, keepdims=True)
    s2 = np.where(norm2 > 1e-4, s2 / np.maximum(norm2, 1e-6), flat)
    return encode_normal_map(s2)


def clean_ao_map(ao: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Heal isolated dark scan pinholes/pits in AO while preserving broad contact occlusion."""
    ao_f = np.clip(ao.astype(np.float32), 0.0, 1.0)
    ao_broad = masked_gaussian(ao_f, valid, sigma=3.0)
    # Any pixel way darker than its local neighborhood is a bake/scan pinhole
    is_pit = valid & (ao_f < np.minimum(0.55, ao_broad - 0.16))
    # Dilate pit mask by 1px to kill dark rim halo
    is_pit_dil = ndimage.binary_dilation(is_pit, iterations=1) & valid
    healed = np.where(is_pit_dil, np.maximum(ao_f, ao_broad * 0.95), ao_f)
    # Mild smooth to erase high-frequency stipple grain in creases
    ao_sm = masked_gaussian(healed, valid, sigma=1.15)
    out = 0.25 * healed + 0.75 * ao_sm
    # Also softly raise absolute floor inside occluded pockets to avoid muddy black holes
    out = np.clip(0.28 + 0.72 * out, 0.0, 1.0)
    return out.astype(np.float32)


def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    return _hash3(ix, iy, np.zeros_like(ix), seed)


def sleek_circuit_traces(
    pos: np.ndarray,
    normal: np.ndarray,
    valid: np.ndarray,
    freq_major: float = 32.0,
    freq_minor: float = 60.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ultra-clean hairline non-overlapping futuristic nanotech circuit traces."""
    def _trace_2d(u: np.ndarray, v: np.ndarray, f: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
        su = u * f
        sv = v * f
        ix = np.floor(su).astype(np.int32)
        iy = np.floor(sv).astype(np.int32)
        fx = su - ix.astype(np.float32)
        fy = sv - iy.astype(np.float32)

        h0 = _hash2(ix, iy, seed)
        h1 = _hash2(ix, iy, seed + 17)
        h2 = _hash2(ix, iy, seed + 43)

        hw = 0.015
        dh = np.abs(fy - 0.5)
        dv = np.abs(fx - 0.5)
        dd1 = np.abs(fx - fy) * 0.7071
        dd2 = np.abs(fx + fy - 1.0) * 0.7071

        s_h = smoothstep(hw + 0.014, hw - 0.007, dh) * (h0 < 0.23)
        s_v = smoothstep(hw + 0.014, hw - 0.007, dv) * ((h0 >= 0.23) & (h0 < 0.46))

        l_h = np.where(h1 < 0.5, fx <= 0.51, fx >= 0.49)
        l_v = np.where(h2 < 0.5, fy <= 0.51, fy >= 0.49)
        s_l = np.maximum(
            smoothstep(hw + 0.014, hw - 0.007, dh) * l_h,
            smoothstep(hw + 0.014, hw - 0.007, dv) * l_v,
        ) * ((h0 >= 0.46) & (h0 < 0.64))

        s_d = smoothstep(hw + 0.014, hw - 0.007, np.where(h1 < 0.5, dd1, dd2)) * ((h0 >= 0.64) & (h0 < 0.78))

        cluster = _hash2(ix // 2, iy // 2, seed + 97)
        active = (cluster > 0.30).astype(np.float32)

        traces = np.maximum.reduce([s_h, s_v, s_l, s_d]) * active
        via_r = np.hypot(fx - 0.5, fy - 0.5)
        via = smoothstep(0.048, 0.022, via_r) * (h2 > 0.80) * ((h0 >= 0.46) & (h0 < 0.64)) * active
        return traces.astype(np.float32), via.astype(np.float32)

    tr1 = _eval_triplanar(pos, normal, lambda u, v: _trace_2d(u, v, freq_major, 13)[0], sharpness=8.0)
    vi1 = _eval_triplanar(pos, normal, lambda u, v: _trace_2d(u, v, freq_major, 13)[1], sharpness=8.0)
    tr2 = _eval_triplanar(pos, normal, lambda u, v: _trace_2d(u, v, freq_minor, 61)[0], sharpness=8.0)
    vi2 = _eval_triplanar(pos, normal, lambda u, v: _trace_2d(u, v, freq_minor, 61)[1], sharpness=8.0)

    macro = fbm_3d(pos, freq=8.0, octaves=2, seed=91, valid_mask=valid)
    mw = smoothstep(0.28, 0.70, macro)

    trace_mask = np.clip((0.76 * tr1 + 0.38 * tr2) * (0.45 + 0.55 * mw), 0.0, 1.0)
    via_mask = np.clip((0.70 * vi1 + 0.35 * vi2) * (0.40 + 0.60 * mw), 0.0, 1.0)
    # Extremely subtle relief etch (no deep trenches/pits!)
    h_etch = 1.0 - np.clip(0.32 * trace_mask + 0.38 * via_mask, 0.0, 1.0)
    n_etch = height_to_normal(h_etch, valid_mask=valid, strength=0.14)
    return trace_mask.astype(np.float32), via_mask.astype(np.float32), n_etch


def dist_to_segment_3d(
    pts: np.ndarray, a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    pa = np.asarray(a, dtype=np.float32)
    pb = np.asarray(b, dtype=np.float32)
    ab = pb - pa
    t = np.clip(np.sum((pts - pa) * ab, axis=-1) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0)
    return np.linalg.norm(pts - (pa + t[..., None] * ab), axis=-1).astype(np.float32), t.astype(np.float32)


def sdf_tapered_seg_2d(
    u: np.ndarray, v: np.ndarray, x0: float, y0: float, x1: float, y1: float, r0: float, r1: float
) -> np.ndarray:
    px, py = u - float(x0), v - float(y0)
    bx, by = float(x1 - x0), float(y1 - y0)
    t = np.clip((px * bx + py * by) / max(bx * bx + by * by, 1e-12), 0.0, 1.0)
    return (np.hypot(px - bx * t, py - by * t) - (float(r0) + (float(r1) - float(r0)) * t)).astype(np.float32)


def sdf_quad_bezier_tapered(
    u: np.ndarray,
    v: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    r0: float,
    r1: float,
    r2: float,
    steps: int = 8,
) -> np.ndarray:
    """Smooth tapered quadratic Bézier SDF sampled as chained tapered capsules."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    d = np.full_like(u, 1e3, dtype=np.float32)
    for i in range(steps):
        ta, tb = float(ts[i]), float(ts[i + 1])
        xa = (1 - ta) ** 2 * p0[0] + 2 * (1 - ta) * ta * p1[0] + ta ** 2 * p2[0]
        ya = (1 - ta) ** 2 * p0[1] + 2 * (1 - ta) * ta * p1[1] + ta ** 2 * p2[1]
        xb = (1 - tb) ** 2 * p0[0] + 2 * (1 - tb) * tb * p1[0] + tb ** 2 * p2[0]
        yb = (1 - tb) ** 2 * p0[1] + 2 * (1 - tb) * tb * p1[1] + tb ** 2 * p2[1]
        ra = (1 - ta) ** 2 * r0 + 2 * (1 - ta) * ta * r1 + ta ** 2 * r2
        rb = (1 - tb) ** 2 * r0 + 2 * (1 - tb) * tb * r1 + tb ** 2 * r2
        d = np.minimum(d, sdf_tapered_seg_2d(u, v, xa, ya, xb, yb, ra, rb))
    return d


def aa_sdf(d: np.ndarray, edge: float = 0.00058) -> np.ndarray:
    return smoothstep(edge, -edge, d)


def save_lock_overlay_v4(
    pos: np.ndarray,
    n_low: np.ndarray,
    rf: np.ndarray,
    rm: np.ndarray,
    rc: np.ndarray,
    m_red: np.ndarray,
    m_watch: np.ndarray,
    valid: np.ndarray,
    out_path: Path,
) -> None:
    """6-panel YELLOW-LOCK diagnostic verifying EVERY SDF hits Wave 1 sculpted relief."""
    p = pos[valid]
    n = n_low[valid]
    comb = -(0.30 * rf[valid] / 5.0e-6 + 0.50 * rm[valid] / 2.0e-5 + 0.20 * rc[valid] / 4.5e-5)
    red = np.clip(m_red[valid] + 0.9 * m_watch[valid], 0.0, 1.0)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    nx, ny, nz = n[:, 0], n[:, 1], n[:, 2]

    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 11)

    def _pan(u, vv, dd, gg, rr, urng, vrng, title, mask=None, w=440, h=440):
        if mask is not None:
            u, vv, dd, gg, rr = u[mask], vv[mask], dd[mask], gg[mask], rr[mask]
        umin, umax = urng
        vmin, vmax = vrng
        mm = (u >= umin) & (u <= umax) & (vv >= vmin) & (vv <= vmax)
        uu, vv, dp, gv, rv = u[mm], vv[mm], dd[mm], gg[mm], rr[mm]
        g = np.clip((gv - 0.14) / 0.45, 0.0, 1.0)
        r = np.clip(rv, 0.0, 1.0)
        col = np.stack([30 + 225 * r, 32 + 218 * g, 52 * (1.0 - 0.55 * np.maximum(g, r))], axis=-1).astype(np.float32)
        px = np.clip(((uu - umin) / (umax - umin) * (w - 1)).astype(np.int32), 0, w - 1)
        py = np.clip(((vmax - vv) / (vmax - vmin) * (h - 1)).astype(np.int32), 0, h - 1)
        o = np.argsort(dp)
        px, py, dp, col = px[o], py[o], dp[o], col[o]
        img = np.full((h, w, 3), 16, dtype=np.float32)
        zb = np.full((h, w), -1e9, dtype=np.float32)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                ppx, ppy = np.clip(px + ox, 0, w - 1), np.clip(py + oy, 0, h - 1)
                upd = dp - (0.0004 if (ox or oy) else 0.0) > zb[ppy, ppx]
                zb[ppy[upd], ppx[upd]] = dp[upd]
                img[ppy[upd], ppx[upd]] = col[upd]
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, w, 20], fill=(8, 10, 16))
        dr.text((6, 4), title, fill=(245, 248, 255), font=font)
        return im

    # Head frame (yaw=-2.5, cx=+0.0110)
    hth = np.radians(-2.5)
    hwf = np.array([np.sin(hth), 0.0, np.cos(hth)], dtype=np.float32)
    hul = np.array([np.cos(hth), 0.0, -np.sin(hth)], dtype=np.float32)
    hx = p @ hul - 0.0110
    hz = p @ hwf
    hnf = n @ hwf

    # Chest frame (yaw=27.0, cx=+0.0205)
    cth = np.radians(27.0)
    cwf = np.array([np.sin(cth), 0.0, np.cos(cth)], dtype=np.float32)
    cul = np.array([np.cos(cth), 0.0, -np.sin(cth)], dtype=np.float32)
    tx = p @ cul - 0.0205
    tz = p @ cwf
    cnf = n @ cwf

    ang_r = np.degrees(np.arctan2(x - (-0.1024), z - 0.0375))
    ang_l = np.degrees(np.arctan2(x - 0.1053, z - (-0.0483)))

    p1 = _pan(hx, y, hz, comb, red, (-0.06, 0.06), (0.915, 1.045), "HEAD [yaw=-2.5 cx=+0.011]", mask=(y > 0.90) & (hz > 0.008) & (hnf > -0.1))
    p2 = _pan(tx, y, tz, comb, red, (-0.155, 0.155), (0.625, 0.915), "CHEST [yaw=27 cx=+0.0205]", mask=(tz > 0.008) & (cnf > 0.08))
    p3 = _pan(-tx, y, -tz, comb, red, (-0.18, 0.18), (0.625, 0.915), "BACK YOKE & SPIDER [yaw=27]", mask=(tz < -0.008) & (cnf < -0.12))
    p4 = _pan(ang_r, y, np.hypot(x + 0.1024, z - 0.0375), comb, red, (-65, 55), (0.16, 0.305), "R-SHIN U-CHEVRON (deg, y)", mask=(x < -0.04) & (y > 0.15) & (y < 0.315))
    p5 = _pan(ang_l, y, np.hypot(x - 0.1053, z + 0.0483), comb, red, (-30, 105), (0.16, 0.305), "L-SHIN V-CHEVRON (deg, y)", mask=(x > 0.04) & (y > 0.15) & (y < 0.315))
    p6 = _pan(x, y, z, comb, red, (-0.21, -0.09), (0.43, 0.565), "R-HAND (front)", mask=(x < -0.09) & (y > 0.43) & (y < 0.57) & (z > 0.06))

    r1 = np.concatenate([np.asarray(p1), np.asarray(p2), np.asarray(p3)], axis=1)
    r2 = np.concatenate([np.asarray(p4), np.asarray(p5), np.asarray(p6)], axis=1)
    Image.fromarray(np.concatenate([r1, r2], axis=0)).save(out_path)
    print(f"[2099 v4] Saved 6-panel alignment lock check: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-only", action="store_true", help="Only render diag_overlay_v4_locked.png")
    args = parser.parse_args()

    print("[2099 v4] Loading Wave 1 watertight baked maps...")
    data = load_baked(BAKED_DIR)
    pos = data["pos"]
    n_low = data["normal_low"]
    n_len = np.linalg.norm(n_low, axis=-1, keepdims=True)
    n_low = np.where(n_len > 1e-6, n_low / np.maximum(n_len, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    ao_raw = data["ao"]
    valid = data["valid"]

    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    nx, ny, nz = n_low[..., 0], n_low[..., 1], n_low[..., 2]

    # ------------------------------------------------------------------
    # SOLVED EXACT WAVE 1 HEAD & TORSO SYMMETRY FRAMES
    # ------------------------------------------------------------------
    # Head frame: yaw=-2.5°, cx=+0.0110 (centered on nose/eye ridges)
    hth = np.radians(-2.5)
    h_left = np.array([np.cos(hth), 0.0, -np.sin(hth)], dtype=np.float32)
    h_fwd = np.array([np.sin(hth), 0.0, np.cos(hth)], dtype=np.float32)
    hx = np.sum(pos * h_left, axis=-1) - 0.0110
    hz = np.sum(pos * h_fwd, axis=-1)
    hn_fwd = np.sum(n_low * h_fwd, axis=-1)
    ahx = np.abs(hx)

    # Chest / torso frame: yaw=27.0°, cx=+0.0205 (dead-center on sternum, skull & abs!)
    cth = np.radians(27.0)
    u_left = np.array([np.cos(cth), 0.0, -np.sin(cth)], dtype=np.float32)
    w_fwd = np.array([np.sin(cth), 0.0, np.cos(cth)], dtype=np.float32)
    tx = np.sum(pos * u_left, axis=-1) - 0.0205
    tz = np.sum(pos * w_fwd, axis=-1)
    atx = np.abs(tx)
    n_fwd = np.sum(n_low * w_fwd, axis=-1)
    n_side = np.sum(n_low * u_left, axis=-1)

    # ------------------------------------------------------------------
    # 1. HEAD / MASK — RAZOR-SHARP SCULPT-LOCKED EYES, NOSE-DAGGER, FANGS, BROWS
    # ------------------------------------------------------------------
    print("[2099 v4] Building razor-sharp Wave 1-locked SDFs...")
    head_r = np.hypot(hx, hz - 0.018)
    m_head = np.maximum(
        smoothstep(0.914, 0.920, y) * smoothstep(0.088, 0.072, head_r),
        smoothstep(0.906, 0.914, y) * smoothstep(0.036, 0.022, ahx) * smoothstep(0.022, 0.045, hz),
    )
    m_face_front = m_head * smoothstep(0.008, 0.024, hz) * smoothstep(-0.14, 0.10, hn_fwd)

    # Central vertical nose-to-chin dagger (crisp clean T-bridge at brow, sharp point at chin)
    nose_poly = [
        (0.000, 1.008),
        (0.0055, 1.006),
        (0.0108, 0.996),
        (0.0108, 0.986),
        (0.0072, 0.971),
        (0.0050, 0.958),
        (0.0028, 0.925),
        (0.000, 0.922),
    ]
    d_nose = sdf_polygon_2d(ahx, y, nose_poly)
    d_nose_bridge = sdf_tapered_seg_2d(ahx, y, 0.000, 1.004, 0.0135, 1.008, 0.0032, 0.0022)
    d_nose_sep = np.minimum(d_nose, d_nose_bridge)

    # Razor-sharp menacing swept almond/blade eyes (separated by crisp cobalt gap!)
    eye_poly = [
        (0.0138, 0.974),
        (0.0242, 0.976),
        (0.0352, 0.992),
        (0.0396, 1.007),
        (0.0326, 1.004),
        (0.0220, 0.990),
        (0.0144, 0.981),
    ]
    d_eye = sdf_polygon_2d(ahx, y, eye_poly)
    m_eyes = aa_sdf(d_eye, 0.00042) * m_face_front * smoothstep(0.020, 0.036, hz) * smoothstep(0.0, 0.16, hn_fwd)

    # Single ultra-clean cheek-fang boomerang (locked straight on sculpted cheek & lower jaw fang!)
    fang_poly = [
        (0.0094, 0.966),
        (0.0228, 0.964),
        (0.0368, 0.974),
        (0.0426, 0.992),
        (0.0422, 0.977),
        (0.0366, 0.962),
        (0.0268, 0.953),
        (0.0220, 0.933),
        (0.0184, 0.941),
        (0.0156, 0.958),
        (0.0076, 0.960),
    ]
    d_fang = sdf_polygon_2d(ahx, y, fang_poly)

    # Sleek tapered forehead brow chevrons sweeping smoothly to crown apex (clean cobalt back head!)
    d_brow1 = sdf_quad_bezier_tapered(ahx, y, (0.0055, 1.006), (0.024, 1.016), (0.034, 1.037), 0.0026, 0.0028, 0.0012, steps=8)
    d_brow2 = sdf_quad_bezier_tapered(ahx, y, (0.0175, 1.005), (0.036, 1.020), (0.044, 1.036), 0.0022, 0.0024, 0.0011, steps=8)

    d_mask_front = np.minimum.reduce([d_nose_sep, d_eye, d_fang, d_brow1, d_brow2])
    m_mask_red = aa_sdf(d_mask_front, 0.00042) * m_face_front
    m_mask_red *= smoothstep(0.920, 0.925, y)

    # ------------------------------------------------------------------
    # 2. CHEST DAY-OF-THE-DEAD SKULL-SPIDER — LOCKED TO YAW=27° CX=+0.0205!
    # ------------------------------------------------------------------
    m_chest_gate = (
        smoothstep(0.625, 0.638, y)
        * smoothstep(0.902, 0.892, y)
        * smoothstep(0.148, 0.132, atx)
        * smoothstep(0.012, 0.028, tz)
        * smoothstep(0.06, 0.28, n_fwd)
    )

    chest_segs = [
        # --- Inner sternum diamond frame (dead-on Wave 1 chest grid!) ---
        ((0.000, 0.878), (0.038, 0.845), 0.0036, 0.0040),
        ((0.038, 0.845), (0.004, 0.806), 0.0040, 0.0034),
        ((0.000, 0.874), (0.000, 0.812), 0.0026, 0.0028),

        # --- Inner collar V-beams framing the diamond cleanly ---
        ((0.056, 0.884), (0.060, 0.848), 0.0044, 0.0048),
        ((0.060, 0.848), (0.013, 0.801), 0.0048, 0.0038),
        ((0.088, 0.874), (0.060, 0.844), 0.0046, 0.0044),

        # --- Main bold outer sweeping spider legs rising straight to red shoulder yoke ---
        ((0.114, 0.864), (0.064, 0.822), 0.0056, 0.0062),
        ((0.064, 0.822), (0.016, 0.790), 0.0062, 0.0046),

        # --- Upper-mid razor lateral spider leg across pec ---
        ((0.018, 0.785), (0.066, 0.804), 0.0038, 0.0034),
        ((0.066, 0.804), (0.106, 0.832), 0.0034, 0.0015),

        # --- Lower razor lateral spider leg across pec ---
        ((0.020, 0.772), (0.066, 0.786), 0.0036, 0.0032),
        ((0.066, 0.786), (0.102, 0.812), 0.0032, 0.0014),

        # --- Day-of-the-Dead Skull Center (crisp, bold, symmetric!) ---
        ((0.000, 0.806), (0.014, 0.796), 0.0038, 0.0040),
        ((0.014, 0.796), (0.019, 0.778), 0.0040, 0.0038),
        ((0.019, 0.778), (0.014, 0.762), 0.0038, 0.0034),
        ((0.014, 0.762), (0.000, 0.760), 0.0034, 0.0032),
        ((0.000, 0.798), (0.000, 0.762), 0.0028, 0.0028),
        ((0.000, 0.754), (0.012, 0.750), 0.0030, 0.0032),
        ((0.012, 0.750), (0.018, 0.734), 0.0032, 0.0014),

        # --- Razor-sharp twin vertical ab-blade spikes locked straight to sculpted abs! ---
        ((0.016, 0.764), (0.021, 0.714), 0.0042, 0.0038),
        ((0.021, 0.714), (0.015, 0.652), 0.0038, 0.0012),
        ((0.031, 0.768), (0.043, 0.718), 0.0048, 0.0042),
        ((0.043, 0.718), (0.035, 0.648), 0.0042, 0.0012),
        ((0.016, 0.768), (0.033, 0.764), 0.0038, 0.0038),
    ]
    d_skull = np.full_like(tx, 1e3)
    for (u0, v0), (u1, v1), r0, r1 in chest_segs:
        d_skull = np.minimum(d_skull, sdf_tapered_seg_2d(atx, y, u0, v0, u1, v1, r0, r1))

    # Crisp cobalt triangular eye socket cutouts inside skull
    skull_eye_hole = [
        (0.0038, 0.789),
        (0.0142, 0.784),
        (0.0108, 0.769),
        (0.0038, 0.773),
    ]
    d_skull = np.maximum(d_skull, -sdf_polygon_2d(atx, y, skull_eye_hole))
    m_skull_spider = aa_sdf(d_skull, 0.00045) * m_chest_gate

    # Clean 3 razor side-rib / lat gill slashes on BOTH flanks (cleanly separated from pec legs)
    m_rib_gate = (
        smoothstep(0.735, 0.744, y)
        * smoothstep(0.805, 0.797, y)
        * smoothstep(0.076, 0.086, atx)
        * smoothstep(0.148, 0.134, atx)
        * smoothstep(-0.042, -0.020, tz)
        * smoothstep(0.082, 0.060, tz)
        * smoothstep(0.32, 0.50, np.abs(n_side))
    )
    d_ribs = np.minimum.reduce([
        sdf_tapered_seg_2d(tz, y, -0.018, 0.780, 0.036, 0.790, 0.0028, 0.0013),
        sdf_tapered_seg_2d(tz, y, -0.016, 0.766, 0.038, 0.776, 0.0028, 0.0013),
        sdf_tapered_seg_2d(tz, y, -0.014, 0.752, 0.034, 0.762, 0.0026, 0.0012),
    ])
    m_ribs = aa_sdf(d_ribs, 0.00046) * m_rib_gate

    # ------------------------------------------------------------------
    # 3. SYMMETRIC HIGH SHOULDER YOKE + CRISP DELTOID FINS + BACK SPIDER
    # ------------------------------------------------------------------
    yoke_front_bot = 0.878 - 0.018 * np.clip((atx - 0.038) / 0.095, 0.0, 1.0) ** 1.15
    yoke_top_front = (
        smoothstep(yoke_front_bot - 0.0008, yoke_front_bot + 0.0008, y)
        * smoothstep(0.916, 0.908, y)
        * smoothstep(0.038, 0.044, atx)
        * smoothstep(-0.040, -0.008, tz)
        * smoothstep(0.145, 0.132, atx * (1.0 - 0.40 * smoothstep(0.865, 0.892, y)))
    )
    # Smooth razor-clean analytic back shoulder yoke (continuous across shoulders, zero step!)
    yoke_back_bot = 0.858 + 0.022 * np.exp(-((atx / 0.055) ** 2)) - 0.026 * np.clip((atx - 0.068) / 0.092, 0.0, 1.0) ** 1.10
    yoke_top_back = (
        smoothstep(yoke_back_bot - 0.0008, yoke_back_bot + 0.0008, y)
        * smoothstep(0.914, 0.908, y)
        * smoothstep(0.006, -0.014, tz)
    )
    # Clean symmetric outer lateral deltoid fins hugging upper shoulder smoothly (no stray rear arm smear!)
    fin_half_w = 0.034 * smoothstep(0.772, 0.872, y) ** 0.92
    deltoid_fin = (
        smoothstep(0.772, 0.775, y)
        * smoothstep(0.892, 0.884, y)
        * smoothstep(0.122, 0.132, atx)
        * smoothstep(fin_half_w + 0.0007, fin_half_w - 0.0007, np.abs(tz + 0.008))
        * smoothstep(0.38, 0.56, np.abs(n_side) + 0.24 * np.maximum(ny, 0.0))
    )
    m_not_head = 1.0 - smoothstep(0.910, 0.916, y)
    # Strict chin-underside exclusion so collar yoke NEVER bleeds onto head jaw/chin!
    m_not_chin = 1.0 - smoothstep(0.060, 0.044, head_r) * smoothstep(0.898, 0.908, y) * smoothstep(0.000, 0.022, hz)
    m_yoke = np.clip(np.maximum.reduce([yoke_top_front, yoke_top_back, deltoid_fin]), 0.0, 1.0) * m_not_head * m_not_chin
    m_yoke *= smoothstep(0.194, 0.188, atx)

    # Razor-sharp angular Upper-Back 2099 Spider Emblem (Back 180° showcase!)
    m_back_gate = (
        smoothstep(-0.025, -0.045, tz)
        * smoothstep(-0.18, -0.36, n_fwd)
        * smoothstep(0.640, 0.652, y)
        * smoothstep(0.892, 0.882, y)
        * smoothstep(0.145, 0.130, atx)
    )
    back_segs = [
        ((0.118, 0.858), (0.048, 0.822), 0.0068, 0.0072),
        ((0.048, 0.822), (0.014, 0.790), 0.0072, 0.0056),
        ((0.056, 0.868), (0.020, 0.830), 0.0052, 0.0046),
        ((0.020, 0.830), (0.000, 0.812), 0.0046, 0.0046),
        ((0.102, 0.828), (0.036, 0.788), 0.0052, 0.0044),
        ((0.019, 0.794), (0.028, 0.728), 0.0058, 0.0046),
        ((0.028, 0.728), (0.012, 0.654), 0.0046, 0.0014),
        ((0.045, 0.788), (0.066, 0.738), 0.0054, 0.0042),
        ((0.066, 0.738), (0.044, 0.672), 0.0042, 0.0014),
    ]
    d_back = np.full_like(tx, 1e3)
    for (u0, v0), (u1, v1), r0, r1 in back_segs:
        d_back = np.minimum(d_back, sdf_tapered_seg_2d(atx, y, u0, v0, u1, v1, r0, r1))
    d_back = np.minimum(d_back, sdf_polygon_2d(atx, y, [(0.000, 0.822), (0.017, 0.792), (0.000, 0.762), (0.000, 0.822)]))
    m_back_emblem = aa_sdf(d_back, 0.00045) * m_back_gate

    # ------------------------------------------------------------------
    # 4. BOTH CURVED FOREARM BLADES (RIGHT -X & LEFT +X) + CRISP STRAPS
    # ------------------------------------------------------------------
    d_rarm, _ = dist_to_segment_3d(pos, (-0.230, 0.680, 0.025), (-0.180, 0.558, 0.115))
    m_rblade = np.maximum.reduce([
        smoothstep(-0.244, -0.252, x) * smoothstep(0.578, 0.585, y) * smoothstep(0.888, 0.878, y) * smoothstep(0.038, 0.044, d_rarm),
        smoothstep(-0.234, -0.244, x) * smoothstep(0.060, 0.044, z) * smoothstep(0.580, 0.588, y) * smoothstep(0.885, 0.875, y) * smoothstep(0.034, 0.040, d_rarm),
        smoothstep(-0.266, -0.278, x) * smoothstep(0.58, 0.60, y) * smoothstep(0.89, 0.878, y),
    ])

    d_larm, _ = dist_to_segment_3d(pos, (0.172, 0.665, -0.155), (0.205, 0.545, -0.082))
    m_lblade = np.maximum(
        smoothstep(-0.188, -0.195, z) * smoothstep(0.035, 0.048, x) * smoothstep(0.232, 0.220, x)
        * smoothstep(0.568, 0.578, y) * smoothstep(0.888, 0.876, y) * smoothstep(0.034, 0.041, d_larm),
        smoothstep(-0.215, -0.228, z) * smoothstep(0.035, 0.052, x) * smoothstep(0.570, 0.585, y) * smoothstep(0.890, 0.875, y),
    )
    m_blades = np.clip(np.maximum(m_rblade, m_lblade), 0.0, 1.0)

    r_strap1 = sdf_tapered_seg_2d(x, y, -0.252, 0.656, -0.196, 0.618, 0.0062, 0.0032)
    r_strap2 = sdf_tapered_seg_2d(x, y, -0.252, 0.620, -0.190, 0.592, 0.0056, 0.0028)
    m_rstrap = (
        aa_sdf(np.minimum(r_strap1, r_strap2), 0.00058)
        * smoothstep(-0.182, -0.192, x)
        * smoothstep(0.015, 0.036, z)
        * smoothstep(0.138, 0.118, z)
        * smoothstep(0.580, 0.588, y)
        * smoothstep(0.680, 0.670, y)
        * (1.0 - m_blades)
    )
    l_strap1 = sdf_tapered_seg_2d(z, y, -0.188, 0.656, -0.118, 0.618, 0.0062, 0.0032)
    l_strap2 = sdf_tapered_seg_2d(z, y, -0.188, 0.618, -0.108, 0.600, 0.0054, 0.0028)
    m_lstrap = (
        aa_sdf(np.minimum(l_strap1, l_strap2), 0.00046)
        * smoothstep(0.138, 0.152, x)
        * smoothstep(0.594, 0.602, y)
        * smoothstep(0.678, 0.668, y)
        * smoothstep(-0.090, -0.104, z)
        * (1.0 - m_blades)
    )
    m_forearm_straps = np.maximum(m_rstrap, m_lstrap)

    # ------------------------------------------------------------------
    # 5. LEFT WRIST MULTIVERSE WATCH (razor brushed silver cuff + dark bezel + cyan LED)
    # ------------------------------------------------------------------
    w_center = np.array([0.203, 0.554, -0.093], dtype=np.float32)
    w_axis = np.array([-0.245, 0.775, -0.582], dtype=np.float32)
    w_axis /= np.linalg.norm(w_axis)
    dp_w = pos - w_center
    ws = np.sum(dp_w * w_axis, axis=-1)
    wr = np.linalg.norm(dp_w - ws[..., None] * w_axis, axis=-1)

    m_watch_gate = (
        smoothstep(0.158, 0.172, x)
        * smoothstep(0.528, 0.536, y)
        * smoothstep(0.582, 0.572, y)
        * smoothstep(0.052, 0.042, wr)
        * (1.0 - m_blades)
    )
    # Crisp tight machined bands + sharp dark inner channel + crisp cyan LED ring/slit
    m_watch_band1 = aa_sdf(np.abs(ws - 0.0072) - 0.0040, 0.00045) * m_watch_gate
    m_watch_band2 = aa_sdf(np.abs(ws + 0.0062) - 0.0040, 0.00045) * m_watch_gate
    m_watch_silver = np.clip(np.maximum(m_watch_band1, m_watch_band2), 0.0, 1.0)
    m_watch_seam = aa_sdf(np.abs(ws - 0.0005) - 0.0022, 0.00042) * m_watch_gate
    m_watch_face_dir = nx * 0.58 + nz * 0.81
    m_watch_face_plate = (
        aa_sdf(np.abs(ws - 0.0005) - 0.0102, 0.00048)
        * smoothstep(0.46, 0.62, m_watch_face_dir)
        * m_watch_gate
    )
    m_watch_silver = np.maximum(m_watch_silver, m_watch_face_plate * (1.0 - 0.92 * m_watch_seam))
    # Razor-sharp cyan LED slit right inside the dark bezel channel
    m_watch_led = (
        aa_sdf(np.abs(ws - 0.0005) - 0.0014, 0.00036)
        * smoothstep(0.38, 0.54, m_watch_face_dir)
        * m_watch_gate
    )
    m_watch_all = np.clip(np.maximum.reduce([m_watch_silver, m_watch_seam, m_watch_led]), 0.0, 1.0)

    # ------------------------------------------------------------------
    # 6. HANDS, CURVED SHIN U/V-CHEVRONS (WAVE 1 LOCKED!), & SOLES
    # ------------------------------------------------------------------
    m_rhand_gate = (
        smoothstep(-0.095, -0.108, x)
        * smoothstep(0.432, 0.440, y)
        * smoothstep(0.562, 0.554, y)
        * smoothstep(0.058, 0.076, z)
        * smoothstep(0.02, 0.16, nz * 0.82 - nx * 0.57)
        * (1.0 - m_blades)
    )
    d_rhand = np.minimum.reduce([
        sdf_tapered_seg_2d(x, y, -0.184, 0.532, -0.153, 0.515, 0.0052, 0.0056),
        sdf_tapered_seg_2d(x, y, -0.153, 0.515, -0.126, 0.528, 0.0056, 0.0038),
        sdf_tapered_seg_2d(x, y, -0.178, 0.546, -0.154, 0.533, 0.0036, 0.0038),
        sdf_tapered_seg_2d(x, y, -0.154, 0.533, -0.135, 0.541, 0.0038, 0.0026),
        sdf_tapered_seg_2d(x, y, -0.168, 0.512, -0.178, 0.478, 0.0032, 0.0016),
        sdf_tapered_seg_2d(x, y, -0.152, 0.512, -0.154, 0.464, 0.0036, 0.0018),
        sdf_tapered_seg_2d(x, y, -0.137, 0.516, -0.122, 0.476, 0.0034, 0.0016),
        sdf_tapered_seg_2d(x, y, -0.128, 0.526, -0.107, 0.518, 0.0028, 0.0016),
    ])
    m_rhand_red = aa_sdf(d_rhand, 0.00044) * m_rhand_gate

    m_lhand_gate = (
        smoothstep(0.170, 0.176, x)
        * smoothstep(0.240, 0.232, x)
        * smoothstep(0.502, 0.508, y)
        * smoothstep(0.544, 0.538, y)
        * smoothstep(-0.092, -0.068, z)
        * smoothstep(0.14, 0.30, nz * 0.85 + nx * 0.52)
        * (1.0 - m_watch_all)
        * (1.0 - m_blades)
    )
    d_lhand = np.minimum.reduce([
        sdf_tapered_seg_2d(x, y, 0.184, 0.525, 0.207, 0.517, 0.0038, 0.0046),
        sdf_tapered_seg_2d(x, y, 0.207, 0.517, 0.227, 0.526, 0.0046, 0.0032),
    ])
    m_lhand_red = aa_sdf(d_lhand, 0.00042) * m_lhand_gate
    m_hands_red = np.maximum(m_rhand_red, m_lhand_red)

    # Right shin curved U-chevron (locked dead-on diag_overlay_v4_locked.png!)
    ang_r = np.degrees(np.arctan2(x - (-0.1024), z - 0.0375))
    m_rshin_gate = smoothstep(-0.04, -0.06, x) * smoothstep(0.165, 0.175, y) * smoothstep(0.296, 0.286, y)
    ru = ang_r * 0.00080
    d_rshin = np.minimum(
        sdf_quad_bezier_tapered(
            ru, y,
            (-39.0 * 0.00080, 0.286),
            (-41.0 * 0.00080, 0.218),
            (-18.0 * 0.00080, 0.184),
            0.0062, 0.0068, 0.0064, steps=8,
        ),
        sdf_quad_bezier_tapered(
            ru, y,
            (-18.0 * 0.00080, 0.184),
            (+14.0 * 0.00080, 0.194),
            (+48.0 * 0.00080, 0.218),
            0.0064, 0.0060, 0.0052, steps=8,
        ),
    )
    m_rshin_red = aa_sdf(d_rshin, 0.00058) * m_rshin_gate

    # Left shin crisp V-chevron (locked dead-on apex +62° y=0.182, right arm leaned to +86°!)
    ang_l = np.degrees(np.arctan2(x - 0.1053, z - (-0.0483)))
    m_lshin_gate = smoothstep(0.04, 0.06, x) * smoothstep(0.165, 0.175, y) * smoothstep(0.296, 0.286, y)
    lu = ang_l * 0.00080
    d_lshin = np.minimum(
        sdf_quad_bezier_tapered(
            lu, y,
            (-10.0 * 0.00080, 0.264),
            (+25.0 * 0.00080, 0.220),
            (+62.0 * 0.00080, 0.182),
            0.0054, 0.0062, 0.0064, steps=8,
        ),
        sdf_quad_bezier_tapered(
            lu, y,
            (+62.0 * 0.00080, 0.182),
            (+86.0 * 0.00080, 0.224),
            (+88.0 * 0.00080, 0.278),
            0.0064, 0.0060, 0.0054, steps=8,
        ),
    )
    m_lshin_red = aa_sdf(d_lshin, 0.00058) * m_lshin_gate
    m_shins_red = np.maximum(m_rshin_red, m_lshin_red)

    m_soles = smoothstep(0.0098, 0.0074, y)

    m_red_suit = np.clip(
        np.maximum.reduce([
            m_mask_red, m_skull_spider, m_ribs, m_yoke,
            m_back_emblem, m_forearm_straps, m_hands_red, m_shins_red,
        ]),
        0.0,
        1.0,
    )
    m_red_suit *= (1.0 - m_watch_all) * (1.0 - m_blades) * (1.0 - m_soles)

    save_lock_overlay_v4(
        pos, n_low, data["relief_fine"], data["relief_med"], data["relief_coarse"],
        m_red_suit, m_watch_all, valid, OUT_DIR / "diag_overlay_v4_locked.png",
    )
    if args.lock_only:
        return

    # ------------------------------------------------------------------
    # 7. SILKY-SMOOTH ELECTRIC COBALT SUIT + HEALED NORMALS & AO
    # ------------------------------------------------------------------
    print("[2099 v4] Healing normals & AO for pit-free silky finish...")
    n_high_clean = clean_normal_high(data["normal_high"], valid)
    curv_clean = curvature_from_normals(n_high_clean, valid, radius=4)
    ao_clean = clean_ao_map(ao_raw, valid)

    print("[2099 v4] Synthesizing sleek satin micro-weave & hairline circuit traces...")
    trace_mask, via_mask, n_circuit = sleek_circuit_traces(pos, n_low, valid, freq_major=32.0, freq_minor=60.0)
    _, n_weave = cloth_weave(pos, n_low, freq=340.0, warp_ratio=0.52, strength=0.09, valid_mask=valid)
    _, n_brushed = brushed_metal(pos, n_low, freq=260.0, stretch=18.0, axis=(0.82, 0.30, 0.48), seed=9, strength=0.55, valid_mask=valid)

    # Rich deep electric cobalt-indigo palette matching reference hero lighting
    col_indigo = hex_to_rgb("#0D155C")
    col_cobalt_dk = hex_to_rgb("#1726A6")
    col_cobalt = hex_to_rgb("#1E32CA")
    col_cobalt_hi = hex_to_rgb("#2E48E4")
    col_cyan_etch = hex_to_rgb("#4276FF")
    col_via_hi = hex_to_rgb("#609EFF")

    macro_var = fbm_3d(pos, freq=8.0, octaves=2, seed=21, valid_mask=valid)
    ao_fac = smoothstep(0.32, 0.90, ao_clean)
    muscle_hi = np.clip(0.34 * smoothstep(-0.06, 0.38, curv_clean) + 0.46 * smoothstep(-0.15, 0.85, ny) + 0.20 * macro_var, 0.0, 1.0)

    albedo = col_cobalt_dk[None, None, :] * (1.0 - ao_fac[..., None]) + col_cobalt[None, None, :] * ao_fac[..., None]
    albedo = blend_layer(albedo, col_indigo, (1.0 - ao_fac) * 0.65)
    albedo = blend_layer(albedo, col_cobalt_hi, muscle_hi * ao_fac * 0.36)

    m_circuit_gain = 1.0 - 0.92 * m_head - 0.65 * np.maximum(m_rhand_gate, m_lhand_gate)
    m_circuit_gain = np.clip(m_circuit_gain, 0.06, 1.0) * (1.0 - m_red_suit) * (1.0 - m_blades) * (1.0 - m_watch_all) * (1.0 - m_soles)
    albedo = blend_layer(albedo, col_cyan_etch, trace_mask * 0.20 * m_circuit_gain)
    albedo = blend_layer(albedo, col_via_hi, via_mask * 0.22 * m_circuit_gain)

    # Silky uniform satin nanotech fabric (brief target: rough ~0.36-0.44!)
    roughness = np.full(pos.shape[:2], 0.405, dtype=np.float32)
    roughness += (macro_var - 0.5) * 0.022
    roughness -= 0.028 * (trace_mask + via_mask * 0.4) * m_circuit_gain
    roughness -= 0.015 * muscle_hi
    roughness += 0.032 * (1.0 - ao_fac)
    roughness = np.clip(roughness, 0.36, 0.44)

    metallic = np.full(pos.shape[:2], 0.16, dtype=np.float32)
    metallic += 0.03 * (trace_mask * 0.6 + via_mask * 0.8) * m_circuit_gain
    metallic = np.clip(metallic, 0.15, 0.20)

    # ------------------------------------------------------------------
    # 8. COMPOSITE RAZOR RUBY MARKINGS, BLADES, BRUSHED WATCH & SOLES
    # ------------------------------------------------------------------
    col_red_suit = hex_to_rgb("#D8121A")
    col_red_shade = hex_to_rgb("#940B12")
    col_red_blade = hex_to_rgb("#C80D14")
    col_red_blade_tip = hex_to_rgb("#E8161C")
    col_red_sole = hex_to_rgb("#BE151B")
    col_silver = hex_to_rgb("#E0E6F0")
    col_bezel = hex_to_rgb("#161B26")
    col_led_cyan = hex_to_rgb("#88F8FF")

    red_suit_col = col_red_shade * (1.0 - ao_fac[..., None]) + col_red_suit * ao_fac[..., None]
    albedo = blend_layer(albedo, red_suit_col, m_red_suit)
    roughness = roughness * (1.0 - m_red_suit) + 0.36 * m_red_suit
    metallic = metallic * (1.0 - m_red_suit) + 0.14 * m_red_suit

    albedo = blend_layer(albedo, hex_to_rgb("#F81C18"), m_eyes * 0.72)
    roughness = roughness * (1.0 - m_eyes) + 0.16 * m_eyes
    metallic = metallic * (1.0 - m_eyes) + 0.08 * m_eyes

    blade_ext_r = np.clip((-x - 0.245) / 0.112, 0.0, 1.0) * smoothstep(0.58, 0.72, y)
    blade_ext_l = np.clip((-z - 0.185) / 0.165, 0.0, 1.0) * smoothstep(0.58, 0.72, y)
    blade_ext = np.maximum(blade_ext_r, blade_ext_l) * m_blades
    blade_edge_curv = smoothstep(0.06, 0.28, np.abs(curv_clean)) * m_blades
    blade_rim = np.clip(0.58 * blade_edge_curv + 0.50 * blade_ext * smoothstep(0.45, 0.95, blade_ext), 0.0, 1.0)

    blade_w = np.clip(blade_ext * 0.42 + blade_edge_curv * 0.46, 0.0, 1.0)[..., None]
    blade_col = (col_red_blade[None, None, :] * (1.0 - blade_w) + col_red_blade_tip[None, None, :] * blade_w).astype(np.float32)
    albedo = blend_layer(albedo, blade_col, m_blades)
    roughness = roughness * (1.0 - m_blades) + (0.21 - 0.04 * blade_rim) * m_blades
    metallic = metallic * (1.0 - m_blades) + (0.26 + 0.08 * blade_rim) * m_blades

    albedo = blend_layer(albedo, col_silver, m_watch_silver)
    roughness = roughness * (1.0 - m_watch_silver) + 0.18 * m_watch_silver
    metallic = metallic * (1.0 - m_watch_silver) + 0.93 * m_watch_silver

    albedo = blend_layer(albedo, col_bezel, m_watch_seam)
    roughness = roughness * (1.0 - m_watch_seam) + 0.26 * m_watch_seam
    metallic = metallic * (1.0 - m_watch_seam) + 0.84 * m_watch_seam

    albedo = blend_layer(albedo, col_led_cyan, m_watch_led)
    roughness = roughness * (1.0 - m_watch_led) + 0.10 * m_watch_led
    metallic = metallic * (1.0 - m_watch_led) + 0.18 * m_watch_led

    albedo = blend_layer(albedo, col_red_sole, m_soles)
    roughness = roughness * (1.0 - m_soles) + 0.50 * m_soles
    metallic = metallic * (1.0 - m_soles) + 0.06 * m_soles

    # ------------------------------------------------------------------
    # 9. ULTRA-SLEEK PIT-FREE NORMAL MAP (zero ripples, zero nrm_z < 0!)
    # ------------------------------------------------------------------
    flat_n = encode_normal_map(np.stack([np.zeros_like(y), np.zeros_like(y), np.ones_like(y)], axis=-1))
    # Silky smooth broad anatomy only — completely removes scan chatter/orange-peel
    n_base = rnm_combine(flat_n, n_high_clean, strength=0.07)
    n_micro_suit = rnm_combine(n_base, n_weave, strength=0.045)
    n_micro_suit = rnm_combine(n_micro_suit, n_circuit, strength=0.08)

    # Crisp subtle molded bevel strictly along razor-sharp red SDF markings
    m_red_soft = masked_gaussian(m_red_suit, valid, sigma=0.45)
    n_red_bevel = height_to_normal(m_red_soft, valid_mask=valid, strength=0.52)
    n_red_layer = rnm_combine(n_base, n_red_bevel, strength=0.75)

    n_blade_base = rnm_combine(flat_n, n_high_clean, strength=0.04)
    n_watch = rnm_combine(rnm_combine(flat_n, n_high_clean, strength=0.10), n_brushed, strength=0.40)

    v_base_dec = decode_normal_map(n_base)
    v_suit = decode_normal_map(n_micro_suit)
    v_red = decode_normal_map(n_red_layer)
    v_blade = decode_normal_map(n_blade_base)
    v_watch = decode_normal_map(n_watch)

    wc = m_circuit_gain[..., None]
    v_cur = v_base_dec * (1.0 - wc) + v_suit * wc
    v_cur = v_cur * (1.0 - m_red_suit[..., None]) + v_red * m_red_suit[..., None]
    v_cur = v_cur * (1.0 - m_blades[..., None]) + v_blade * m_blades[..., None]
    v_cur = v_cur * (1.0 - m_watch_silver[..., None]) + v_watch * m_watch_silver[..., None]
    v_cur = v_cur * (1.0 - m_soles[..., None]) + v_base_dec * m_soles[..., None]

    # Enforce finite unit normals strictly positive-Z everywhere!
    v_cur = np.where(np.isfinite(v_cur), v_cur, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    v_cur[..., 2] = np.maximum(v_cur[..., 2], 0.35)
    vn = np.linalg.norm(v_cur, axis=-1, keepdims=True)
    v_cur = np.where(vn > 1e-6, v_cur / np.maximum(vn, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    normal_out = encode_normal_map(v_cur)

    # ------------------------------------------------------------------
    # 10. CONTROLLED GLOWING RUBY & CYAN EMISSIVE (TIGHT 2 px DILATION!)
    # ------------------------------------------------------------------
    emissive = np.zeros_like(albedo, dtype=np.float32)
    # Razor glowing ruby skull-spider chest & back emblems (pure deep ruby, zero coral shift!)
    em_emblems = np.clip(m_skull_spider + m_back_emblem, 0.0, 1.0)
    emissive += (em_emblems * 0.28)[..., None] * np.array([1.0, 0.015, 0.010], dtype=np.float32)
    # Crisp mask eyes glowing vivid ruby-red (no salmon washout!)
    emissive += (m_eyes * 0.78)[..., None] * np.array([1.0, 0.02, 0.015], dtype=np.float32)
    # Forearm blades: deep ruby core + bright edge glow
    blade_em_strength = (0.08 + 0.44 * blade_rim + 0.14 * blade_ext) * m_blades
    emissive += np.clip(blade_em_strength, 0.0, 0.74)[..., None] * np.array([1.0, 0.012, 0.010], dtype=np.float32)
    # Watch razor cyan LED slit
    emissive += (m_watch_led * 0.95)[..., None] * np.array([0.14, 0.92, 1.0], dtype=np.float32)
    emissive = np.clip(emissive, 0.0, 1.0)

    # Diagnostics
    nv = float(valid.sum())
    print("[2099 v4] Zone coverage (% of valid texels):")
    for nm, arr in [
        ("mask_red", m_mask_red),
        ("eyes", m_eyes),
        ("skull_spider", m_skull_spider),
        ("ribs", m_ribs),
        ("yoke", m_yoke),
        ("back_emblem", m_back_emblem),
        ("blades_total", m_blades),
        ("forearm_straps", m_forearm_straps),
        ("watch_silver", m_watch_silver),
        ("watch_seam", m_watch_seam),
        ("watch_led", m_watch_led),
        ("hands_red", m_hands_red),
        ("rshin_red", m_rshin_red),
        ("lshin_red", m_lshin_red),
        ("soles", m_soles),
    ]:
        cnt = int((arr[valid] > 0.5).sum())
        print(f"  {nm:16s}: {cnt:7d} px ({100.0 * cnt / nv:5.2f}%)")

    n_out_dec = decode_normal_map(normal_out)
    print(f"[2099 v4] out normal nrm_z min={n_out_dec[valid, 2].min():.4f}, mean={n_out_dec[valid, 2].mean():.4f}, <0={(n_out_dec[valid, 2] < 0).sum()}")
    print(f"[2099 v4] roughness valid p05={np.percentile(roughness[valid], 5):.3f}, med={np.median(roughness[valid]):.3f}, p95={np.percentile(roughness[valid], 95):.3f}")

    # Save albedo, orm, normal with normal 16px gutter dilation (pass emissive_rgb=None!)
    saved = save_pbr_maps(
        OUT_DIR,
        albedo_rgb=albedo,
        ao=ao_clean,
        roughness=roughness,
        metallic=metallic,
        normal_rgb=normal_out,
        valid_mask=valid,
        emissive_rgb=None,
        dilate_px=16,
        ao_lift=0.22,
    )

    # Save emissive separately with TIGHT 2 px UV dilation (zero WebGL mipmap halo!)
    em_dil = dilate_uv_map(emissive, valid, pixels=2, fill_value=(0.0, 0.0, 0.0))
    em_u8 = (np.clip(em_dil, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    p_em = OUT_DIR / "emissive.png"
    Image.fromarray(em_u8, mode="RGB").save(p_em)
    saved["emissive"] = p_em

    # Verify emissive dilation stats
    em_mask = em_u8.max(axis=-1) > 12
    em_val = int((em_mask & valid).sum())
    em_gut = int((em_mask & (~valid)).sum())
    dist_from_valid = ndimage.distance_transform_edt(~valid)
    max_gut_d = float(dist_from_valid[em_mask & (~valid)].max()) if em_gut > 0 else 0.0
    print(f"[2099 v4] emissive tight dilation: valid={em_val}, gutter={em_gut}, max_gutter_dist={max_gut_d:.2f} px")
    print(f"[2099 v4] Saved PBR maps: {saved}")


if __name__ == "__main__":
    main()
