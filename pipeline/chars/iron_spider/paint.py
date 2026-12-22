#!/usr/bin/env python3
"""Hyper-detailed AAA PBR nanotech painter for Iron Spider (MCU-inspired).

Pass 5 — Symmetrical Solid Eyes + Ultra-Sleek Nanotech Armor (on Wave 1 85k watertight bake):
1. Head-local anatomical symmetry frame measured directly from the new
   `baked/iron_spider/` 3D mesh + AO/relief symmetry plane:
   origin=[-0.0403, 0.7100, 0.0949], yaw=10.0°, roll=+4.0°, pitch=-4.0°.
2. Mirror-identical angular MCU eye frames (`#0A0C10`, roughness 0.18) and solid
   uniform luminous cool ice-white lenses (`#EEF7FF`, uniform emissive `#E2F4FF`),
   composited STRICTLY LAST across albedo, emissive, roughness, metallic, AO,
   and normal — zero web lines cross either lens or bleed over the outer border!
3. Outlier-clamped valid-masked normal smoothing eliminates crumpled scan/decimation
   ripples on helmet, body plates, and all 4 gold pincer stalks.
4. Sparse razor-thin 12-ray geometric helmet webbing aligned to sculpted AO grooves,
   plus sleek uniform geometric web lines on neck, torso, forearms, and boots.
5. Anodized crimson plates (`#9E141E`–`#C41B26`), stealthy obsidian-navy gunmetal
   armor, gleaming champagne-gold chest/back spider piping & 4 pure-gold pincers.
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/antigravity/spider_pipeline/lib")
from paint_utils import (
    blend_layer,
    brushed_metal,
    cloth_weave,
    decode_normal_map,
    dilate_uv_map,
    encode_normal_map,
    fbm_3d,
    height_to_normal,
    hex_mesh,
    hex_to_rgb,
    load_baked,
    rnm_combine,
    save_pbr_maps,
    sdf_polygon_2d,
    sdf_segment_2d,
    smoothstep,
)

BAKED_DIR = Path("/home/antigravity/spider_pipeline/baked/iron_spider")
OUT_DIR = Path("/home/antigravity/spider_pipeline/chars/iron_spider")

# Verified exact head-local bilateral symmetry frame on NEW Wave 1 bake
HEAD_ORIGIN = np.array([-0.0403, 0.7100, 0.0949], dtype=np.float32)
HEAD_YAW_DEG = 10.0
HEAD_PITCH_DEG = -4.0
HEAD_ROLL_DEG = 4.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _yaw_pitch_frame(yaw_deg: float, pitch_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, p = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    fwd = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)], dtype=np.float32)
    fwd /= np.linalg.norm(fwd)
    up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up_w, fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    return right, up, fwd


def _head_sym_frame(yaw_deg: float, pitch_deg: float, roll_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build orthonormal head frame where `right` is the exact symmetry-plane normal."""
    y, r = np.deg2rad(yaw_deg), np.deg2rad(roll_deg)
    f_pl = np.array([np.sin(y), 0.0, np.cos(y)], dtype=np.float32)
    f_pl /= np.linalg.norm(f_pl)
    up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    r0 = np.cross(up_w, f_pl); r0 /= np.linalg.norm(r0)
    u0 = np.cross(f_pl, r0)
    r_pl = (np.cos(r) * r0 + np.sin(r) * u0).astype(np.float32)
    r_pl /= np.linalg.norm(r_pl)
    u_base = np.cross(f_pl, r_pl); u_base /= np.linalg.norm(u_base)
    th = np.deg2rad(pitch_deg)
    fwd = (np.cos(th) * f_pl + np.sin(th) * u_base).astype(np.float32)
    fwd /= np.linalg.norm(fwd)
    up = np.cross(fwd, r_pl).astype(np.float32)
    up /= np.linalg.norm(up)
    return r_pl, up, fwd


def _rot_around_up(r: np.ndarray, u: np.ndarray, f: np.ndarray, yaw_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    th = np.deg2rad(yaw_deg)
    f2 = (np.cos(th) * f + np.sin(th) * r).astype(np.float32)
    f2 /= np.linalg.norm(f2)
    r2 = np.cross(u, f2).astype(np.float32)
    r2 /= np.linalg.norm(r2)
    return r2, u.astype(np.float32), f2


def _project_uv(pts: np.ndarray, origin: np.ndarray, right: np.ndarray, up: np.ndarray, fwd: np.ndarray):
    rel = pts - origin[None, :]
    return rel @ right, rel @ up, rel @ fwd


def _polyline_dist(u: np.ndarray, v: np.ndarray, pts_list: list[tuple[float, float]]) -> np.ndarray:
    d = np.full(u.shape, 1e9, dtype=np.float32)
    for (x0, y0), (x1, y1) in zip(pts_list[:-1], pts_list[1:]):
        d = np.minimum(d, sdf_segment_2d(u, v, x0, y0, x1, y1))
    return d


def _poly_mask(u: np.ndarray, v: np.ndarray, pts_list: list[tuple[float, float]], aa: float = 0.0014) -> np.ndarray:
    sd = sdf_polygon_2d(u, v, pts_list)
    return smoothstep(aa, -aa, sd)


def _mirror_poly_x(pts_list: list[tuple[float, float]], u_sym: float = 0.0) -> list[tuple[float, float]]:
    return [(2.0 * u_sym - x, y) for x, y in reversed(pts_list)]


def _mirror_line_x(pts_list: list[tuple[float, float]], u_sym: float = 0.0) -> list[tuple[float, float]]:
    return [(2.0 * u_sym - x, y) for x, y in pts_list]


def _smooth_eye_poly(ctrl_pts: list[tuple[float, float]], sharp_indices: set[int], samples_per_seg: int = 5) -> list[tuple[float, float]]:
    """Closed Catmull-Rom curve keeping specified corner vertices razor-sharp."""
    n = len(ctrl_pts)
    p = np.asarray(ctrl_pts, dtype=np.float64)
    out: list[tuple[float, float]] = []
    for i in range(n):
        p0 = p[(i - 1) % n]
        p1 = p[i]
        p2 = p[(i + 1) % n]
        p3 = p[(i + 2) % n]
        # Reduce tangents to linear at sharp corners so inner/outer tips stay crisp
        t1 = (p2 - p1) if (i in sharp_indices) else 0.5 * (p2 - p0)
        t2 = (p2 - p1) if (((i + 1) % n) in sharp_indices) else 0.5 * (p3 - p1)
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            q = h00 * p1 + h10 * t1 + h01 * p2 + h11 * t2
            out.append((float(q[0]), float(q[1])))
    return out


def _framed_bar(dist: np.ndarray, half_w: float, border_w: float = 0.0012, aa: float = 0.0005):
    """Return (gold_fill, dark_border) masks for a razor-sharp machined armor bar."""
    gold = smoothstep(half_w + aa, half_w - aa, dist)
    outer = smoothstep(half_w + border_w + aa, half_w + border_w - aa, dist)
    border = np.clip(outer - gold, 0.0, 1.0)
    return gold, border


def _line_mask(dist: np.ndarray, half_w: float, aa: float = 0.00024) -> np.ndarray:
    return smoothstep(half_w + aa, max(half_w - aa, 0.0), dist)


def _smooth_normal_map_valid(
    n_rgb: np.ndarray,
    valid: np.ndarray,
    sigma: float = 3.2,
    keep_detail: float = 0.08,
    flat_blend: float = 0.62,
) -> np.ndarray:
    """Outlier-clamped valid-masked normal smoothing removing crumpled scan ripples."""
    n_vec = decode_normal_map(n_rgb)
    # Clamp rare inverted/spiky tangent normals before filtering
    z_clamped = np.maximum(n_vec[..., 2], 0.45)
    xy_mag = np.hypot(n_vec[..., 0], n_vec[..., 1])
    max_xy = np.float32(0.55)
    xy_scale = np.where(xy_mag > max_xy, max_xy / np.maximum(xy_mag, 1e-6), 1.0)
    n_clean = np.stack([n_vec[..., 0] * xy_scale, n_vec[..., 1] * xy_scale, z_clamped], axis=-1)
    n_norm = np.linalg.norm(n_clean, axis=-1, keepdims=True)
    n_clean = n_clean / np.maximum(n_norm, 1e-6)

    w = valid.astype(np.float32)
    denom = np.maximum(ndimage.gaussian_filter(w, sigma=sigma), 1e-5)
    smoothed = np.zeros_like(n_clean)
    for c in range(3):
        smoothed[..., c] = ndimage.gaussian_filter(n_clean[..., c] * w, sigma=sigma) / denom

    flat = np.zeros_like(n_clean)
    flat[..., 2] = 1.0
    macro = (1.0 - flat_blend) * smoothed + flat_blend * flat
    blended = keep_detail * n_clean + (1.0 - keep_detail) * macro
    norm = np.linalg.norm(blended, axis=-1, keepdims=True)
    blended = np.where(norm > 1e-6, blended / np.maximum(norm, 1e-6), flat)
    return encode_normal_map(blended.astype(np.float32))


def segment_pincers_and_arms(pts_valid: np.ndarray) -> dict[str, np.ndarray]:
    """Topologically isolate the 4 pincer legs + right/left arms via BFS."""
    scene = trimesh.load(BAKED_DIR / "lowpoly_uv.glb", process=False)
    mesh = trimesh.util.concatenate(list(scene.geometry.values())) if isinstance(scene, trimesh.Scene) else scene
    v_raw = np.asarray(mesh.vertices, dtype=np.float32)
    f_raw = np.asarray(mesh.faces, dtype=np.int32)

    keys = np.round(v_raw * 1e5).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    verts = uniq.astype(np.float32) * 1e-5
    faces = inv[f_raw]
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    e = np.concatenate([e, e[:, ::-1]], axis=0)
    n = len(verts)
    adj = csr_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n))
    adj.sum_duplicates()
    indptr, indices = adj.indptr, adj.indices

    def _bfs(seeds: list[int], stop: np.ndarray) -> np.ndarray:
        vis = np.zeros(n, dtype=bool)
        q = deque()
        for s in seeds:
            if not stop[s] and not vis[s]:
                vis[s] = True
                q.append(int(s))
        while q:
            u = q.popleft()
            for v in indices[indptr[u]:indptr[u + 1]]:
                if not vis[v] and not stop[v]:
                    vis[v] = True
                    q.append(int(v))
        return vis

    bn = np.array([0.13, -0.06, -0.99], dtype=np.float32)
    bn /= np.linalg.norm(bn)
    ref_back = np.array([-0.02, 0.58, -0.04], dtype=np.float32)
    d_back_v = (verts - ref_back[None, :]) @ bn

    pincer_seeds: list[int] = []
    for bm in [
        (verts[:, 0] < -0.15) & (verts[:, 1] > 0.85),
        (verts[:, 0] > 0.18) & (verts[:, 1] > 0.80),
        (verts[:, 0] > 0.18) & (verts[:, 1] > 0.22) & (verts[:, 1] < 0.35),
        (verts[:, 0] < -0.20) & (verts[:, 1] > 0.30) & (verts[:, 1] < 0.42),
    ]:
        pincer_seeds.extend(np.where(bm)[0][:25].tolist())

    stop_pincer = (
        (verts[:, 1] > 0.50)
        & (verts[:, 1] < 0.67)
        & (np.abs(verts[:, 0] + 0.02) < 0.095)
        & (d_back_v < 0.022)
    )
    pincer_v = _bfs(pincer_seeds, stop_pincer)

    rarm_seeds = np.where((verts[:, 2] > 0.30) & (~pincer_v))[0].tolist()
    stop_rarm = pincer_v | (verts[:, 2] < 0.09) | (verts[:, 0] < 0.015)
    rarm_v = _bfs(rarm_seeds, stop_rarm)

    larm_seeds = np.where((verts[:, 0] < -0.25) & (verts[:, 1] > 0.56) & (~pincer_v))[0].tolist()
    stop_larm = pincer_v | (verts[:, 0] > -0.095) | (verts[:, 1] < 0.53)
    larm_v = _bfs(larm_seeds, stop_larm)

    tree = cKDTree(verts)
    _, nn = tree.query(pts_valid, k=1)
    d_back_q = (pts_valid - ref_back[None, :]) @ bn
    return {
        "pincer": pincer_v[nn],
        "rarm": rarm_v[nn],
        "larm": larm_v[nn],
        "d_back": d_back_q.astype(np.float32),
    }


def _arm_cyl_coords(pts: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (axial_s_meters, angle_rad, radial_m) around segment p0->p1."""
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    t_hat = axis / max(length, 1e-6)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(t_hat, up_ref))) > 0.9:
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u_hat = np.cross(up_ref, t_hat); u_hat /= np.linalg.norm(u_hat)
    v_hat = np.cross(t_hat, u_hat)
    rel = pts - p0[None, :]
    s = rel @ t_hat
    cu = rel @ u_hat
    cv = rel @ v_hat
    ang = np.arctan2(cv, cu)
    rad = np.hypot(cu, cv)
    return s.astype(np.float32), ang.astype(np.float32), rad.astype(np.float32)


def _helmet_web_lines(
    pts: np.ndarray,
    hc: np.ndarray,
    hr: np.ndarray,
    hu: np.ndarray,
    hf: np.ndarray,
) -> np.ndarray:
    """Razor-thin symmetric 12-ray ellipsoidal MCU web lines snapped to sculpted AO grooves."""
    rel = pts - hc[None, :]
    x = (rel @ hr) / 0.97           # exact symmetry plane u = 0
    y = ((rel @ hu) - 0.0010) / 1.07
    z = ((rel @ hf) - 0.0040) / 0.98
    r = np.maximum(np.linalg.norm(np.stack([x, y, z], axis=-1), axis=-1), 1e-5)

    theta = np.arccos(np.clip(z / r, -1.0, 1.0))  # [0, pi] from nose bridge
    phi_from_up_deg = np.rad2deg(np.abs(np.arctan2(x, y)))  # 0 at top, 180 at bottom, exact L/R mirror

    # 12 sparse iconic MCU radial rays aligned to sculpted helmet grooves
    ray_angles_deg = (0.0, 29.0, 55.0, 95.0, 125.0, 156.0, 180.0)
    d_ang_deg = np.full_like(phi_from_up_deg, 999.0)
    for ra in ray_angles_deg:
        d_ang_deg = np.minimum(d_ang_deg, np.abs(phi_from_up_deg - ra))

    ray_arc_m = np.deg2rad(d_ang_deg) * 0.056 * np.maximum(np.sin(theta), 0.14)
    ray_gate = smoothstep(0.08, 0.14, theta) * smoothstep(2.96, 2.82, theta)
    w_rays = _line_mask(ray_arc_m, half_w=0.00068, aa=0.00018) * ray_gate

    # Concentric scalloped web rings with exact smooth concave arcs snapped to sculpted grooves
    ra_arr = np.asarray(ray_angles_deg, dtype=np.float32)
    idx = np.clip(np.searchsorted(ra_arr, phi_from_up_deg, side="right") - 1, 0, len(ra_arr) - 2)
    a0 = ra_arr[idx]
    a1 = ra_arr[idx + 1]
    t_seg = np.clip((phi_from_up_deg - a0) / np.maximum(a1 - a0, 1e-4), 0.0, 1.0)
    scallop = 0.030 * np.sin(np.pi * t_seg)
    ring_thetas = (0.37, 0.64, 0.92, 1.23, 1.54, 1.86, 2.18, 2.50)
    d_ring = np.full_like(theta, 999.0)
    for rt in ring_thetas:
        d_ring = np.minimum(d_ring, np.abs((theta + scallop) - rt))
    ring_arc_m = d_ring * 0.056
    ring_gate = smoothstep(0.24, 0.30, theta) * smoothstep(2.85, 2.68, theta)
    w_rings = _line_mask(ring_arc_m, half_w=0.00066, aa=0.00020) * ring_gate

    return np.clip(np.maximum(w_rays, w_rings), 0.0, 1.0)


def _grid_web_lines(coord_a: np.ndarray, coord_b: np.ndarray, step_a: float, step_b: float, hw_a: float = 0.00072, hw_b: float = 0.00068) -> np.ndarray:
    """Clean, anti-aliased uniform geometric web lines on curved suit panels."""
    pa = (coord_a / step_a) % 1.0
    da = np.minimum(pa, 1.0 - pa) * step_a
    pb = (coord_b / step_b) % 1.0
    db = np.minimum(pb, 1.0 - pb) * step_b
    return np.clip(np.maximum(_line_mask(da, hw_a, 0.00030), _line_mask(db, hw_b, 0.00030)), 0.0, 1.0)


def _font(sz: int = 11):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
    return ImageFont.truetype(p, size=sz) if Path(p).exists() else ImageFont.load_default()


def render_preview_sheet(
    pts: np.ndarray,
    nrm: np.ndarray,
    albedo: np.ndarray,
    emissive: np.ndarray,
    ao: np.ndarray,
    out_path: Path,
    mask_body: np.ndarray,
    hr: np.ndarray,
    hu: np.ndarray,
    hf: np.ndarray,
) -> None:
    def _panel(cam_fwd, origin, ulim, vlim, title, mask_extra=None, w=480, h=520, splat=1,
               pitch_deg=0.0, yaw_deg=None, basis=None):
        if basis is not None:
            r, up, f = basis
        elif yaw_deg is not None:
            r, up, f = _yaw_pitch_frame(yaw_deg, pitch_deg)
        else:
            f = cam_fwd / np.linalg.norm(cam_fwd)
            r = np.cross(np.array([0, 1, 0], np.float32), f); r /= np.linalg.norm(r)
            up = np.cross(f, r)
        rel = pts - origin[None, :]
        u, v, dp = rel @ r, rel @ up, rel @ f
        mk = (u >= ulim[0]) & (u <= ulim[1]) & (v >= vlim[0]) & (v <= vlim[1]) & ((nrm @ f) > -0.2)
        if mask_extra is not None:
            mk &= mask_extra
        u, v, dp = u[mk], v[mk], dp[mk]
        l1 = (0.35 * r + 0.55 * up + 0.75 * f); l1 /= np.linalg.norm(l1)
        lam = np.clip((nrm[mk] @ f) * 0.55 + (nrm[mk] @ l1) * 0.35 + 0.34, 0.20, 1.15)[:, None]
        is_em = (emissive[mk].max(axis=-1) > 0.1)[:, None]
        col_lit = albedo[mk] * lam * (0.55 + 0.45 * ao[mk, None])
        col = np.clip(np.where(is_em, emissive[mk] * 1.15, col_lit), 0.0, 1.0)
        sc = min((w - 20) / (ulim[1] - ulim[0]), (h - 32) / (vlim[1] - vlim[0]))
        dw, dh = (ulim[1] - ulim[0]) * sc, (vlim[1] - vlim[0]) * sc
        ox, oy = 10 + (w - 20 - dw) * 0.5, 24 + (h - 32 - dh) * 0.5
        px = np.clip(np.round((u - ulim[0]) * sc + ox).astype(np.int32), 0, w - 1)
        py = np.clip(np.round((vlim[1] - v) * sc + oy).astype(np.int32), 0, h - 1)
        ord_ = np.argsort(dp, kind="mergesort")
        px, py, col = px[ord_], py[ord_], col[ord_]
        cu = np.clip(col * 255 + 0.5, 0, 255).astype(np.uint8)
        canvas = np.full((h, w, 3), (26, 29, 38), dtype=np.uint8)
        for dy in range(-splat, splat + 1):
            for dx in range(-splat, splat + 1):
                if abs(dx) + abs(dy) <= splat:
                    canvas[np.clip(py + dy, 0, h - 1), np.clip(px + dx, 0, w - 1)] = cu
        im = Image.fromarray(canvas)
        ImageDraw.Draw(im).text((8, 6), title, fill=(245, 248, 255), font=_font(12))
        return im

    hr_l, hu_l, hf_l = _rot_around_up(hr, hu, hf, -35.0)
    hr_r, hu_r, hf_r = _rot_around_up(hr, hu, hf, +35.0)
    panels = [
        _panel(np.array([0, 0, 1], np.float32), np.array([0, 0.51, 0], np.float32), (-0.36, 0.36), (-0.52, 0.52), "FRONT (+Z) full"),
        _panel(np.array([0, 0, -1], np.float32), np.array([0, 0.51, 0], np.float32), (-0.36, 0.36), (-0.52, 0.52), "BACK (-Z) full"),
        _panel(None, HEAD_ORIGIN, (-0.052, 0.052), (-0.052, 0.052), f"HEAD FRONT y={HEAD_YAW_DEG:.0f} p={HEAD_PITCH_DEG:.0f} r={HEAD_ROLL_DEG:.0f}", mask_body, basis=(hr, hu, hf)),
        _panel(None, HEAD_ORIGIN, (-0.052, 0.052), (-0.052, 0.052), "HEAD 3/4L (-35) / CHEST", mask_body, basis=(hr_l, hu_l, hf_l)),
        _panel(np.array([0, 0, 1], np.float32), np.array([-0.020, 0.510, 0.030], np.float32), (-0.14, 0.14), (-0.15, 0.15), "CHEST yaw=-20 (body)", mask_body, yaw_deg=-20.0),
        _panel(np.array([0, 0, -1], np.float32), np.array([-0.020, 0.510, 0.030], np.float32), (-0.15, 0.15), (-0.15, 0.15), "BACK yaw=+160 (body)", mask_body, yaw_deg=160.0),
        _panel(np.array([1, 0, 0], np.float32), np.array([-0.020, 0.510, 0.030], np.float32), (-0.14, 0.14), (-0.15, 0.15), "TORSO RIGHT (+tr, body)", mask_body, yaw_deg=70.0),
        _panel(None, HEAD_ORIGIN, (-0.052, 0.052), (-0.052, 0.052), "HEAD 3/4R (+35)", mask_body, basis=(hr_r, hu_r, hf_r)),
        _panel(np.array([1, 0, 0], np.float32), np.array([0.08, 0.50, 0.22], np.float32), (-0.20, 0.20), (-0.16, 0.16), "RIGHT ARM (+X)", mask_body),
        _panel(np.array([0, 0, -1], np.float32), np.array([-0.19, 0.63, -0.15], np.float32), (-0.15, 0.15), (-0.11, 0.11), "LEFT ARM (-Z)", mask_body),
        _panel(np.array([0, 0, 1], np.float32), np.array([0.02, 0.20, 0.0], np.float32), (-0.28, 0.28), (-0.21, 0.21), "LEGS FRONT yaw=-20", mask_body, yaw_deg=-20.0),
        _panel(np.array([0, 0, -1], np.float32), np.array([0.02, 0.20, 0.0], np.float32), (-0.28, 0.28), (-0.21, 0.21), "LEGS BACK yaw=+160", mask_body, yaw_deg=160.0),
    ]
    sheet = Image.new("RGB", (480 * 4, 520 * 3), (14, 16, 22))
    for i, im in enumerate(panels):
        sheet.paste(im, ((i % 4) * 480, (i // 4) * 520))
    sheet.save(out_path)
    print(f"[paint] Saved preview sheet: {out_path}")


# ---------------------------------------------------------------------------
# Main Painting Logic
# ---------------------------------------------------------------------------

def paint_iron_spider(preview_only: bool = False) -> None:
    print("[paint] Loading baked buffers...")
    b = load_baked(BAKED_DIR)
    valid = b["valid"]
    h_img, w_img = valid.shape
    pos_all = b["pos"]
    nrm_all = b["normal_low"]
    rf_all = b["relief_fine"]
    rm_all = b["relief_med"]
    ao_all = b["ao"]
    n_high_raw = b["normal_high"]

    pts = pos_all[valid]
    nrm = nrm_all[valid]
    rf = rf_all[valid]
    rm = rm_all[valid]
    ao = ao_all[valid]
    n_pts = pts.shape[0]
    print(f"[paint] Valid texels: {n_pts:,}")

    # Aggressive outlier-clamped valid-masked normal smoothing -> ultra-sleek machined armor!
    print("[paint] Smoothing scan chatter in normal_high (head / body / pincers)...")
    n_high_head = _smooth_normal_map_valid(n_high_raw, valid, sigma=4.0, keep_detail=0.02, flat_blend=0.88)
    n_high_sleek = _smooth_normal_map_valid(n_high_raw, valid, sigma=3.8, keep_detail=0.03, flat_blend=0.84)
    n_high_pincer = _smooth_normal_map_valid(n_high_raw, valid, sigma=3.5, keep_detail=0.06, flat_blend=0.80)

    # 1. Exact topological BFS segmentation
    print("[paint] Running topological BFS for pincer legs & arms...")
    seg = segment_pincers_and_arms(pts)
    is_pincer = seg["pincer"].astype(np.float32)
    is_rarm_bfs = seg["rarm"]
    is_larm_bfs = seg["larm"]
    d_back = seg["d_back"]
    is_body = ~seg["pincer"]

    # 2. Local anatomical coordinate frames
    hr, hu, hf = _head_sym_frame(HEAD_YAW_DEG, HEAD_PITCH_DEG, HEAD_ROLL_DEG)
    hc = HEAD_ORIGIN
    uh, vh, dh = _project_uv(pts, hc, hr, hu, hf)
    print(f"[paint] Head symmetry frame: origin={hc.tolist()} yaw={HEAD_YAW_DEG} pitch={HEAD_PITCH_DEG} roll={HEAD_ROLL_DEG}")
    print(f"[paint]   hr={hr.round(6).tolist()} hu={hu.round(6).tolist()} hf={hf.round(6).tolist()}")

    tr, tu, tf = _yaw_pitch_frame(-20.0, 0.0)
    tc = np.array([-0.020, 0.510, 0.030], dtype=np.float32)
    ut, vt, dt = _project_uv(pts, tc, tr, tu, tf)
    # Keep spine centerline straight & clean for crisp symmetric spider bars
    ut_front = ut - (-0.052 + 0.052 * vt)

    br, bu, bf = -tr, tu, -tf
    ub, vb, db = _project_uv(pts, tc, br, bu, bf)
    ub_back = ub - (0.014 - 0.010 * vb)

    sr_r, sr_u, sr_f = _yaw_pitch_frame(70.0, 0.0)
    us_r, vs_r, ds_r = _project_uv(pts, tc, sr_r, sr_u, sr_f)
    sl_r, sl_u, sl_f = _yaw_pitch_frame(-110.0, 0.0)
    us_l, vs_l, ds_l = _project_uv(pts, tc, sl_r, sl_u, sl_f)

    px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]

    # Mild smooth relief for subtle metallic bevel shading ONLY (NOT lumpy web scars!)
    rmn = np.clip(rm / 4.5e-5, -1.5, 1.5)

    # 3. Sleek Refined Palette (matches iron spider.png closely!)
    red_dark = hex_to_rgb("#9E141E")
    red_base = hex_to_rgb("#BC1923")
    red_hi = hex_to_rgb("#C41B26")

    # Stealthy obsidian-navy gunmetal-blue
    navy_dark = hex_to_rgb("#080C16")
    navy_base = hex_to_rgb("#0F1728")
    navy_hi = hex_to_rgb("#1A2642")

    gold_shadow = hex_to_rgb("#C09944")
    gold_base = hex_to_rgb("#E6C472")
    gold_hi = hex_to_rgb("#FAE39C")

    gunmetal_web = hex_to_rgb("#0E1118")
    gunmetal_seam = hex_to_rgb("#06080D")
    titanium_dark = hex_to_rgb("#1B1F2A")
    titanium_mid = hex_to_rgb("#484F5E")
    black_core = hex_to_rgb("#090B10")
    eye_frame_col = hex_to_rgb("#0A0C10")
    eye_lens_col = hex_to_rgb("#EEF7FF")
    eye_emissive_col = hex_to_rgb("#E2F4FF")
    boot_trim_col = hex_to_rgb("#E6D2A2")

    w_red = np.zeros(n_pts, dtype=np.float32)
    w_gold = np.zeros(n_pts, dtype=np.float32)
    w_black = np.zeros(n_pts, dtype=np.float32)
    w_bar_border = np.zeros(n_pts, dtype=np.float32)
    w_metal_dark = np.zeros(n_pts, dtype=np.float32)
    w_eye_frame = np.zeros(n_pts, dtype=np.float32)
    w_eye_lens = np.zeros(n_pts, dtype=np.float32)
    w_boot_trim = np.zeros(n_pts, dtype=np.float32)

    body_f = is_body.astype(np.float32)
    is_not_arms = (~is_larm_bfs) & (~is_rarm_bfs)

    # --- A. HEAD, CHIN & NECK ---
    head_r = np.linalg.norm(
        (pts - np.array([-0.038, 0.708, 0.090], np.float32)[None, :]) * np.array([1.0, 0.90, 0.96], np.float32),
        axis=-1,
    )
    m_head = smoothstep(0.095, 0.075, head_r) * is_not_arms * body_f
    neck_r = np.hypot(px + 0.032, pz - 0.068)
    m_neck = smoothstep(0.068, 0.050, neck_r) * smoothstep(0.576, 0.594, py) * smoothstep(0.72, 0.67, py) * is_not_arms * body_f
    w_red = np.maximum(w_red, np.maximum(m_head, m_neck))

    # --- A2. 100% MIRROR-SYMMETRIC MCU EYE FRAMES & SOLID LUMINOUS LENSES ---
    # Exact symmetry plane u = 0.0000 (verified to 0.86 mm 3D & AO bilateral symmetry!)
    eye_ctrl_L = [
        (-0.0079, -0.0044),  # 0: inner tip
        (-0.0096, +0.0003),  # 1: inner brow rise
        (-0.0154, +0.0048),  # 2: angled straight brow slope
        (-0.0232, +0.0096),  # 3: upper brow sweep
        (-0.0294, +0.0122),  # 4: sharp angular MCU outer-top corner tip
        (-0.0291, +0.0034),  # 5: outer edge
        (-0.0250, -0.0039),  # 6: fuller outer-lower arc (~8% wider belly)
        (-0.0188, -0.0081),  # 7: fuller lower belly
        (-0.0126, -0.0084),  # 8: fuller inner-lower bottom
        (-0.0085, -0.0067),  # 9: smooth return into inner tip
    ]
    eye_lens_L = _smooth_eye_poly(eye_ctrl_L, sharp_indices={0, 4}, samples_per_seg=6)
    eye_lens_R = _mirror_poly_x(eye_lens_L, u_sym=0.0)
    eye_front_gate = smoothstep(0.016, 0.028, dh) * smoothstep(0.04, 0.22, nrm @ hf) * (m_head > 0.2)

    sd_el_L = sdf_polygon_2d(uh, vh, eye_lens_L)
    sd_el_R = sdf_polygon_2d(uh, vh, eye_lens_R)
    sd_el = np.minimum(sd_el_L, sd_el_R)
    # Crisp bold jet-black frame: uniform 3.3 mm + gentle +1.0 mm lower-inner wrap covering sculpted ridge!
    eye_frame_w = 0.0033 + 0.0010 * smoothstep(0.004, -0.003, vh) * smoothstep(0.025, 0.012, np.abs(uh))
    w_eye_lens = smoothstep(0.00055, -0.00055, sd_el) * eye_front_gate
    w_eye_frame = smoothstep(eye_frame_w + 0.00055, eye_frame_w - 0.00055, sd_el) * eye_front_gate
    # Tight 0.5 mm clearance halo outside black frame so bridge web lines stay bold & crisp
    w_eye_clear = smoothstep(eye_frame_w + 0.0006, eye_frame_w + 0.0001, sd_el) * eye_front_gate
    # Anti-glare socket rim collar immediately outside black frame (matte-satin, zero Fresnel slash)
    w_eye_collar = smoothstep(eye_frame_w + 0.0048, eye_frame_w + 0.0028, sd_el) * eye_front_gate
    # Subtle natural socket shadow right beneath the outer rim (matches Ref Zoom)
    w_eye_step_ao = smoothstep(eye_frame_w + 0.0034, eye_frame_w + 0.0005, sd_el) * (1.0 - w_eye_frame) * eye_front_gate

    # --- B. TORSO (Crisp Opaque Symmetric Chest/Back Spider + Sleek Obsidian-Navy Waist/Sides!) ---
    in_torso_y = smoothstep(0.355, 0.372, py) * smoothstep(0.675, 0.655, py) * body_f * is_not_arms
    # Pure crisp spatial hemisphere gates
    front_gate = smoothstep(-0.008, 0.002, dt) * in_torso_y
    back_gate = smoothstep(-0.008, 0.002, db) * in_torso_y
    # Clean lateral torso gates based on |ut_front| (never clips or notches ribcage mid-bar!)
    side_mask = smoothstep(0.036, 0.048, np.abs(ut_front)) * in_torso_y

    # Front central red chest/abs panel (cleanly bounded inside crisp gold piping!)
    front_red_poly = [
        (-0.044, +0.106), (+0.044, +0.106),
        (+0.044, +0.068), (+0.031, +0.052),
        (+0.028, +0.028), (+0.028, -0.020),
        (+0.028, -0.068), (+0.032, -0.100),
        (+0.022, -0.118), (0.000, -0.130),
        (-0.022, -0.118), (-0.032, -0.100),
        (-0.028, -0.068), (-0.028, -0.020),
        (-0.028, +0.028), (-0.031, +0.052),
        (-0.044, +0.068),
    ]
    front_red_sd = sdf_polygon_2d(ut_front, vt, front_red_poly)
    front_red_m = smoothstep(0.0011, -0.0011, front_red_sd) * front_gate
    w_red = np.maximum(w_red, front_red_m)

    # Upper inner red collar triangle strictly above collarbone gold bar
    collar_red = _poly_mask(ut_front, vt, [(-0.052, +0.098), (+0.052, +0.098), (+0.034, +0.068), (-0.034, +0.068)], 0.0012) * front_gate
    w_red = np.maximum(w_red, collar_red)

    # Sleek thin champagne-gold edge piping ONLY along the bottom V-border of the red ab panel!
    ab_bot_V = [(-0.032, -0.100), (-0.022, -0.118), (0.000, -0.130), (+0.022, -0.118), (+0.032, -0.100)]
    d_ab_bot = _polyline_dist(ut_front, vt, ab_bot_V)
    ab_g, ab_b = _framed_bar(d_ab_bot, half_w=0.0024, border_w=0.0015, aa=0.0008)
    w_gold = np.maximum(w_gold, ab_g * front_gate)
    w_bar_border = np.maximum(w_bar_border, ab_b * front_gate)

    pelvis_cut = smoothstep(0.398, 0.386, py) * body_f * is_not_arms
    w_red *= np.where(pelvis_cut > 0.5, front_red_m, 1.0)

    # Chest Black Glossy Spider Core (100% crisp symmetric MCU silhouette!)
    core_front_poly = [
        (-0.012, +0.044), (+0.012, +0.044),
        (+0.019, +0.032), (+0.012, +0.018),
        (+0.016, +0.000), (0.000, -0.022),
        (-0.016, +0.000), (-0.012, +0.018),
        (-0.019, +0.032),
    ]
    core_f_sd = sdf_polygon_2d(ut_front, vt, core_front_poly)
    w_core_f = smoothstep(0.0009, -0.0009, core_f_sd) * front_gate
    w_black = np.maximum(w_black, w_core_f)
    cf_gold, cf_bdr = _framed_bar(np.abs(core_f_sd - 0.0030), half_w=0.0024, border_w=0.0015, aa=0.0008)
    w_gold = np.maximum(w_gold, cf_gold * front_gate)
    w_bar_border = np.maximum(w_bar_border, cf_bdr * front_gate)

    # Razor-sharp symmetric champagne-gold chest spider bars + collar chevron!
    f_collar_pts = [(-0.056, +0.090), (-0.034, +0.068), (0.000, +0.061), (+0.034, +0.068), (+0.056, +0.090)]
    f_leg1_L = [(-0.014, +0.040), (-0.040, +0.056), (-0.062, +0.078), (-0.095, +0.088)]
    f_leg2_L = [(-0.017, +0.031), (-0.052, +0.043), (-0.084, +0.062), (-0.114, +0.070)]
    f_leg3_L = [(-0.013, +0.021), (-0.042, +0.004), (-0.056, -0.024), (-0.090, -0.048)]
    f_leg4_L = [(-0.011, +0.006), (-0.030, -0.028), (-0.032, -0.068), (-0.050, -0.098)]

    d_f_bars = _polyline_dist(ut_front, vt, f_collar_pts)
    for leg in (f_leg1_L, f_leg2_L, f_leg3_L, f_leg4_L):
        d_f_bars = np.minimum(d_f_bars, _polyline_dist(ut_front, vt, leg))
        d_f_bars = np.minimum(d_f_bars, _polyline_dist(ut_front, vt, _mirror_line_x(leg, 0.0)))
    fg_bar, fb_bar = _framed_bar(d_f_bars, half_w=0.0033, border_w=0.0017, aa=0.0008)
    # Clip inner bar caps strictly outside the black spider core so zero rounded bumps poke in!
    w_gold = np.maximum(w_gold, fg_bar * front_gate * (1.0 - w_core_f))
    w_bar_border = np.maximum(w_bar_border, fb_bar * front_gate * (1.0 - w_core_f))

    # Continuous wraparound side ribcage bars in (dt, vt) -> ZERO mid-ribcage notch or truncation!
    # Connects smoothly from front chest region (dt=+0.038) cleanly around ribcage to back (dt=-0.052)
    rib_bar_hi = [(-0.058, +0.010), (-0.018, +0.004), (+0.020, -0.008), (+0.046, -0.022)]
    rib_bar_lo = [(-0.058, -0.040), (-0.018, -0.045), (+0.020, -0.048), (+0.048, -0.050)]
    d_rib = np.minimum(_polyline_dist(dt, vt, rib_bar_hi), _polyline_dist(dt, vt, rib_bar_lo))
    side_y_lim = smoothstep(-0.072, -0.058, vt) * smoothstep(0.032, 0.020, vt)
    # Clean seamless fade only past the front/back spider endpoints (zero horizontal step!)
    side_dt_lim = smoothstep(-0.068, -0.056, dt) * smoothstep(0.058, 0.044, dt)
    rg_s, rb_s = _framed_bar(d_rib, half_w=0.0029, border_w=0.0015, aa=0.0008)
    w_gold = np.maximum(w_gold, rg_s * side_mask * side_y_lim * side_dt_lim)
    w_bar_border = np.maximum(w_bar_border, rb_s * side_mask * side_y_lim * side_dt_lim)

    # Back Spider Emblem — clean symmetric V-shape crimson ribs + crisp opaque gold spider bars!
    back_red_poly = [
        (-0.034, +0.122), (+0.034, +0.122),
        (+0.048, +0.068), (+0.042, +0.008),
        (+0.034, -0.062), (+0.016, -0.088),
        (0.000, -0.094), (-0.016, -0.088),
        (-0.034, -0.062), (-0.042, +0.008),
        (-0.048, +0.068),
    ]
    back_red_sd = sdf_polygon_2d(ub_back, vb, back_red_poly)
    w_red = np.maximum(w_red, smoothstep(0.0011, -0.0011, back_red_sd) * back_gate)
    # Crisp thin gold trim + dark border framing the ENTIRE lower back red V-panel
    br_g, br_b = _framed_bar(np.abs(back_red_sd), half_w=0.0023, border_w=0.0015, aa=0.0008)
    w_gold = np.maximum(w_gold, br_g * smoothstep(-0.025, -0.045, vb) * back_gate)
    w_bar_border = np.maximum(w_bar_border, br_b * smoothstep(-0.025, -0.045, vb) * back_gate)

    # Compact glossy black back spider hub centered cleanly between the 4 sockets
    back_core_poly = [
        (-0.014, +0.088), (+0.014, +0.088),
        (+0.019, +0.062), (+0.012, +0.040),
        (0.000, +0.028), (-0.012, +0.040),
        (-0.019, +0.062),
    ]
    bc_sd = sdf_polygon_2d(ub_back, vb, back_core_poly)
    w_core_b = smoothstep(0.0009, -0.0009, bc_sd) * back_gate
    w_black = np.maximum(w_black, w_core_b)
    bg_c, bb_c = _framed_bar(np.abs(bc_sd - 0.0028), half_w=0.0024, border_w=0.0015, aa=0.0008)
    w_gold = np.maximum(w_gold, bg_c * back_gate)
    w_bar_border = np.maximum(w_bar_border, bb_c * back_gate)

    b_leg1_L = [(-0.014, +0.076), (-0.048, +0.094), (-0.086, +0.088)]
    b_leg2_L = [(-0.016, +0.054), (-0.054, +0.040), (-0.092, +0.010)]
    b_leg3_L = [(-0.012, +0.036), (-0.048, +0.002), (-0.076, -0.040)]
    b_leg4_L = [(-0.008, +0.022), (-0.030, -0.035), (-0.036, -0.086)]
    d_b_bars = np.full(n_pts, 1e9, dtype=np.float32)
    for leg in (b_leg1_L, b_leg2_L, b_leg3_L, b_leg4_L):
        d_b_bars = np.minimum(d_b_bars, _polyline_dist(ub_back, vb, leg))
        d_b_bars = np.minimum(d_b_bars, _polyline_dist(ub_back, vb, _mirror_line_x(leg, 0.0)))
    bg_bar, bb_bar = _framed_bar(d_b_bars, half_w=0.0032, border_w=0.0017, aa=0.0008)
    w_gold = np.maximum(w_gold, bg_bar * back_gate * (1.0 - w_core_b))
    w_bar_border = np.maximum(w_bar_border, bb_bar * back_gate * (1.0 - w_core_b))

    # Clear lower back / pelvis cleanly to sleek obsidian-navy! (NO chunky belt!)
    pelvis_clear = smoothstep(0.382, 0.368, py) * body_f * is_not_arms
    front_keep_tip = _poly_mask(ut_front, vt, [(-0.024, -0.105), (+0.024, -0.105), (0.0, -0.130)], 0.0012) * front_gate
    w_red = np.where(pelvis_clear > 0.5, w_red * front_keep_tip, w_red)
    # Guarantee zero red panel bleed onto any pincer socket root!
    w_red *= (1.0 - is_pincer)

    # --- C. ARMS (Smooth Geometric Wrist Gauntlets & Clean Shoulder Trim!) ---
    # 1) RIGHT ARM (+X, +Z forward hand)
    ra_m = is_rarm_bfs.astype(np.float32) * body_f
    ra_s, ra_ang, _ = _arm_cyl_coords(pts, np.array([0.095, 0.560, 0.060], np.float32), np.array([0.095, 0.415, 0.390], np.float32))
    ra_red_arm = smoothstep(0.128, 0.135, pz) * smoothstep(0.42, 0.40, pz)
    ra_shld_g, ra_shld_b = _framed_bar(np.abs(pz - 0.132), half_w=0.0028, border_w=0.0014, aa=0.0008)
    # Compact sleek dorsal gold wrist gauntlet using PURE smooth cylindrical coords (ZERO noisy nrm!)
    ra_cuff_z = smoothstep(0.264, 0.269, pz) * smoothstep(0.296, 0.291, pz)
    ra_cuff_dorsal = smoothstep(0.20, 0.38, np.cos(ra_ang - 0.55))
    ra_gauntlet = ra_cuff_z * ra_cuff_dorsal
    ra_wrist_g, ra_wrist_b = _framed_bar(np.abs(pz - 0.295), half_w=0.0026, border_w=0.0012, aa=0.0008)
    ra_hand = smoothstep(0.297, 0.303, pz)

    w_red = np.maximum(w_red, ra_m * np.maximum(ra_red_arm * (1.0 - ra_gauntlet), ra_hand))
    w_gold = np.maximum(w_gold, ra_m * np.maximum(ra_gauntlet, np.maximum(ra_wrist_g, ra_shld_g)))
    w_bar_border = np.maximum(w_bar_border, ra_m * np.maximum(ra_wrist_b, ra_shld_b))
    ra_deltoid_navy = ra_m * smoothstep(0.131, 0.123, pz) * (1.0 - ra_shld_g)
    w_red *= (1.0 - ra_deltoid_navy)

    # 2) LEFT ARM (-X, -Z outstretched arm)
    la_m = is_larm_bfs.astype(np.float32) * body_f
    la_s, la_ang, _ = _arm_cyl_coords(pts, np.array([-0.100, 0.625, -0.045], np.float32), np.array([-0.315, 0.655, -0.255], np.float32))
    la_red_arm = smoothstep(-0.128, -0.135, px) * smoothstep(-0.34, -0.32, px)
    la_shld_g, la_shld_b = _framed_bar(np.abs(px + 0.130), half_w=0.0028, border_w=0.0014, aa=0.0008)
    # Compact sleek dorsal gold wrist gauntlet using PURE smooth cylindrical coords (ZERO noisy nrm!)
    la_cuff_x = smoothstep(-0.224, -0.229, px) * smoothstep(-0.255, -0.250, px)
    la_cuff_dorsal = smoothstep(0.15, 0.35, np.cos(la_ang - 1.15))
    la_gauntlet = la_cuff_x * la_cuff_dorsal
    la_wrist_g, la_wrist_b = _framed_bar(np.abs(px + 0.253), half_w=0.0026, border_w=0.0012, aa=0.0008)
    la_hand = smoothstep(-0.256, -0.262, px)

    w_red = np.maximum(w_red, la_m * np.maximum(la_red_arm * (1.0 - la_gauntlet), la_hand))
    w_gold = np.maximum(w_gold, la_m * np.maximum(la_gauntlet, np.maximum(la_wrist_g, la_shld_g)))
    w_bar_border = np.maximum(w_bar_border, la_m * np.maximum(la_wrist_b, la_shld_b))
    la_deltoid_navy = la_m * smoothstep(-0.129, -0.121, px) * (1.0 - la_shld_g)
    w_red *= (1.0 - la_deltoid_navy)

    # --- D. LEGS, KNEES & BOOTS (Pure Smooth Spatial Trims — ZERO noisy nrm jaggedness!) ---
    in_legs = smoothstep(0.320, 0.295, py) * body_f * is_not_arms
    is_rleg = in_legs * smoothstep(-0.01, 0.03, px)
    is_lleg = in_legs * smoothstep(0.01, -0.03, px)

    rl_front = np.clip((pz - 0.085) * 6.5 + (px - 0.16) * 2.5, -1.0, 1.0)
    rl_boot_y = 0.175 + 0.022 * rl_front
    ll_front = np.clip((pz + 0.025) * 6.5 - (px + 0.18) * 2.5, -1.0, 1.0)
    ll_boot_y = 0.180 + 0.024 * ll_front

    rl_red_boot = is_rleg * smoothstep(rl_boot_y + 0.0015, rl_boot_y - 0.0015, py)
    ll_red_boot = is_lleg * smoothstep(ll_boot_y + 0.0015, ll_boot_y - 0.0015, py)
    w_red = np.maximum(w_red, np.maximum(rl_red_boot, ll_red_boot))

    # Razor-clean gold boot-top collar lines
    rl_bg, rl_bb = _framed_bar(np.abs(py - (rl_boot_y + 0.003)), half_w=0.0024, border_w=0.0012, aa=0.0007)
    ll_bg, ll_bb = _framed_bar(np.abs(py - (ll_boot_y + 0.003)), half_w=0.0024, border_w=0.0012, aa=0.0007)
    w_gold = np.maximum(w_gold, np.maximum(is_rleg * rl_bg, is_lleg * ll_bg))
    w_bar_border = np.maximum(w_bar_border, np.maximum(is_rleg * rl_bb, is_lleg * ll_bb))

    # Razor-clean gold knee chevron accent (front only, smooth spatial fade!)
    rl_knee_front = is_rleg * smoothstep(0.10, 0.36, rl_front)
    ll_knee_front = is_lleg * smoothstep(0.10, 0.36, ll_front)
    rl_kg, rl_kb = _framed_bar(np.abs(py - (0.226 + 0.015 * rl_front)), half_w=0.0020, border_w=0.0011, aa=0.0007)
    ll_kg, ll_kb = _framed_bar(np.abs(py - (0.234 + 0.015 * ll_front)), half_w=0.0020, border_w=0.0011, aa=0.0007)
    w_gold = np.maximum(w_gold, np.maximum(rl_knee_front * rl_kg, ll_knee_front * ll_kg))
    w_bar_border = np.maximum(w_bar_border, np.maximum(rl_knee_front * rl_kb, ll_knee_front * ll_kb))

    rl_s, rl_ang, _ = _arm_cyl_coords(pts, np.array([0.16, 0.25, 0.08], np.float32), np.array([0.27, 0.02, 0.16], np.float32))
    ll_s, ll_ang, _ = _arm_cyl_coords(pts, np.array([-0.19, 0.25, -0.02], np.float32), np.array([-0.24, 0.03, -0.07], np.float32))

    # --- E. 4 MECHANICAL PINCER LEGS (100% Pure Satin Champagne Gold + Clean Compact Back Sockets!) ---
    # Zero noisy relief-based crease speckles on shafts!
    pincer_socket = is_pincer * smoothstep(0.032, 0.023, d_back) * (py > 0.53) * (py < 0.67) * (np.abs(px + 0.02) < 0.10)
    pincer_dark = np.clip(pincer_socket * 0.96, 0.0, 1.0)
    w_gold = np.maximum(w_gold, is_pincer * (1.0 - pincer_dark))
    w_metal_dark = np.maximum(w_metal_dark, pincer_dark)

    # -----------------------------------------------------------------------
    # 4. Razor-Thin Geometric 3D Web Lines (Zero Blobby Scan Scars!)
    # -----------------------------------------------------------------------
    print("[paint] Synthesizing razor-thin geometric 3D web lines...")
    web_head = _helmet_web_lines(pts, hc, hr, hu, hf)
    web_neck = _grid_web_lines(np.arctan2(pz - 0.068, px + 0.032) * 0.045, py, 0.024, 0.022, 0.00058, 0.00056)
    web_torso_f = _grid_web_lines(ut_front, vt, 0.022, 0.022, 0.00058, 0.00056)
    web_torso_b = _grid_web_lines(ub_back, vb, 0.024, 0.024, 0.00058, 0.00056)
    web_rarm = _grid_web_lines(ra_s, ra_ang * 0.028, 0.026, 0.020, 0.00058, 0.00056)
    web_larm = _grid_web_lines(la_s, la_ang * 0.028, 0.026, 0.020, 0.00058, 0.00056)
    web_rleg = _grid_web_lines(rl_s, rl_ang * 0.038, 0.032, 0.028, 0.00060, 0.00058)
    web_lleg = _grid_web_lines(ll_s, ll_ang * 0.038, 0.032, 0.028, 0.00060, 0.00058)

    # Combine smoothly per anatomical zone (purely geometric, zero scan blotches!)
    web_geom = np.zeros(n_pts, dtype=np.float32)
    web_geom = np.where(m_head > 0.3, web_head, web_geom)
    neck_only = (m_neck > 0.3) & (m_head <= 0.3)
    web_geom = np.where(neck_only, web_neck, web_geom)
    torso_f_zone = (front_gate > 0.25) & (m_head <= 0.3) & (m_neck <= 0.3)
    web_geom = np.where(torso_f_zone, web_torso_f, web_geom)
    torso_b_zone = (back_gate > 0.25) & (m_head <= 0.3) & (m_neck <= 0.3)
    web_geom = np.where(torso_b_zone, web_torso_b, web_geom)
    web_geom = np.where(ra_m > 0.3, web_rarm, web_geom)
    web_geom = np.where(la_m > 0.3, web_larm, web_geom)
    web_geom = np.where(rl_red_boot > 0.3, web_rleg, web_geom)
    web_geom = np.where(ll_red_boot > 0.3, web_lleg, web_geom)

    # Hard-clear web lines everywhere inside the eye frame + outer halo margin!
    web_geom = np.where(w_eye_clear > 0.01, 0.0, web_geom)

    # Subtle sleek silver-champagne pinstripe along the clean geometric boot web ridges!
    boot_any = np.maximum(rl_red_boot, ll_red_boot)
    w_boot_trim = boot_any * web_geom * 0.32  # crisp subtle metallic catchlight on shin grid like iron spider.png!

    # -----------------------------------------------------------------------
    # 5. Seamless 3D Micro-Textures
    # -----------------------------------------------------------------------
    print("[paint] Generating 3D nanotech micro-textures...")
    _, hex_cell_2d, hex_edge_2d, hex_n_2d = hex_mesh(
        pos_all, nrm_all, freq=280.0, line_width=0.10, bevel=0.06, strength=0.16, valid_mask=valid
    )
    weave_h_2d, weave_n_2d = cloth_weave(
        pos_all, nrm_all, freq=360.0, warp_ratio=0.55, strength=0.15, valid_mask=valid
    )
    brush_h_2d, brush_n_2d = brushed_metal(
        pos_all, nrm_all, freq=240.0, stretch=16.0, axis=(0.15, 0.95, 0.25), seed=5, strength=0.14, valid_mask=valid
    )
    macro_fbm = fbm_3d(pts, freq=20.0, octaves=3, seed=7)

    hex_edge = hex_edge_2d[valid]
    hex_cell = hex_cell_2d[valid]
    weave_h = weave_h_2d[valid]
    brush_h = brush_h_2d[valid]

    # -----------------------------------------------------------------------
    # 6. Composite Sleek AAA PBR Channels (non-eye suit layers FIRST!)
    # -----------------------------------------------------------------------
    print("[paint] Compositing sleek AAA PBR channels...")

    # 1) Obsidian-Navy Gunmetal-Blue Satin Armor (sleek tactical satin, zero sandy sparkle!)
    navy_var = np.clip(0.50 + 0.22 * (ao - 0.80) + 0.08 * np.tanh(rmn * 0.45) - 0.07 * (macro_fbm - 0.5), 0.0, 1.0)
    alb = navy_dark[None, :] * (1.0 - navy_var[:, None]) + navy_hi[None, :] * navy_var[:, None]
    alb = alb * 0.52 + navy_base[None, :] * 0.48
    alb *= (0.975 + 0.05 * weave_h[:, None])
    rough = 0.38 + 0.04 * (1.0 - weave_h) + 0.03 * (1.0 - ao)
    metal = np.full(n_pts, 0.42, dtype=np.float32)
    deep_seam = smoothstep(-0.82, -1.30, rmn) * (1.0 - is_pincer)
    alb = blend_layer(alb, gunmetal_seam, deep_seam * 0.65)
    rough = np.where(deep_seam > 0.35, np.maximum(rough, 0.44), rough)

    # 2) Silky Anodized Satin Crimson Plates (#9E141E - #C41B26, matches Ref Zoom Hot Toys finish!)
    red_var = np.clip(0.48 + 0.22 * (ao - 0.78) + 0.06 * np.tanh(rmn * 0.4) - 0.06 * (macro_fbm - 0.5), 0.0, 1.0)
    red_col = red_dark[None, :] * (1.0 - red_var[:, None]) + red_hi[None, :] * red_var[:, None]
    red_col = red_col * 0.54 + red_base[None, :] * 0.46
    red_col *= (0.98 + 0.025 * hex_cell[:, None] - 0.035 * hex_edge[:, None])
    # Crisp dark charcoal geometric web lines (zero pale fuzzy edges!)
    red_col = blend_layer(red_col, hex_to_rgb("#0B0E14"), web_geom * 0.96)
    red_base_r = np.where(m_head > 0.3, 0.44, 0.40)
    red_base_m = np.where(m_head > 0.3, 0.30, 0.34)
    red_rough = red_base_r + 0.03 * hex_edge + 0.10 * web_geom
    red_metal = red_base_m - 0.20 * web_geom

    m_r = np.clip(w_red, 0.0, 1.0)
    alb = blend_layer(alb, red_col, m_r)
    rough = rough * (1.0 - m_r) + red_rough * m_r
    metal = metal * (1.0 - m_r) + red_metal * m_r

    # Anti-glare socket rim collar (matte-satin red outside eye frame + subtle socket step AO)
    m_ec = np.clip(w_eye_collar * (1.0 - w_eye_frame), 0.0, 1.0)
    rough = rough * (1.0 - m_ec) + 0.62 * m_ec
    metal = metal * (1.0 - m_ec) + 0.05 * m_ec

    # Subtle silver-champagne gleam inside boot web lines
    m_bt = np.clip(w_boot_trim, 0.0, 1.0)
    alb = blend_layer(alb, boot_trim_col, m_bt * 0.72)
    rough = rough * (1.0 - m_bt) + 0.26 * m_bt
    metal = metal * (1.0 - m_bt) + 0.85 * m_bt

    # Razor-crisp dark gunmetal outer border seams around every gold bar/collar
    m_bdr = np.clip(w_bar_border * (1.0 - w_gold) * (1.0 - w_eye_clear), 0.0, 1.0)
    alb = blend_layer(alb, gunmetal_seam, m_bdr * 0.96)
    rough = rough * (1.0 - m_bdr) + 0.42 * m_bdr
    metal = metal * (1.0 - m_bdr) + 0.30 * m_bdr

    # 3) Sleek Satin Champagne Gold Trim, Spider Bars & 4 Pure-Gold Pincer Legs
    gold_var = np.clip(0.55 + 0.10 * np.tanh(rmn * 0.4) + 0.14 * (ao - 0.76) + 0.06 * (brush_h - 0.5), 0.0, 1.0)
    gold_col = gold_shadow[None, :] * (1.0 - gold_var[:, None]) + gold_hi[None, :] * gold_var[:, None]
    gold_col = gold_col * 0.46 + gold_base[None, :] * 0.54
    pincer_tip = is_pincer * smoothstep(0.18, 0.28, np.hypot(px, pz) + np.maximum(py - 0.78, 0.0) * 1.4)
    gold_col = blend_layer(gold_col, hex_to_rgb("#FBE7AD"), pincer_tip * 0.30)
    gold_rough = 0.28 + 0.03 * (1.0 - brush_h) - 0.02 * pincer_tip
    gold_metal = np.where(is_pincer > 0.5, 0.92, 0.90)

    m_g = np.clip(w_gold * (1.0 - w_eye_clear), 0.0, 1.0)
    alb = blend_layer(alb, gold_col, m_g)
    rough = rough * (1.0 - m_g) + gold_rough * m_g
    metal = metal * (1.0 - m_g) + gold_metal * m_g

    # 4) Compact Dark Titanium Ball-Sockets on Pincers
    ti_var = np.clip(0.42 + 0.28 * (ao - 0.45) + 0.16 * (brush_h - 0.5), 0.0, 1.0)
    ti_col = titanium_dark[None, :] * (1.0 - ti_var[:, None]) + titanium_mid[None, :] * ti_var[:, None]
    m_md = np.clip(w_metal_dark, 0.0, 1.0)
    alb = blend_layer(alb, ti_col, m_md)
    rough = rough * (1.0 - m_md) + 0.34 * m_md
    metal = metal * (1.0 - m_md) + 0.82 * m_md

    # 5) Sleek Jet-Black Spider Core (chest & back!)
    m_bk = np.clip(w_black * (1.0 - w_gold) * (1.0 - w_eye_clear), 0.0, 1.0)
    alb = blend_layer(alb, black_core, m_bk)
    rough = rough * (1.0 - m_bk) + 0.28 * m_bk
    metal = metal * (1.0 - m_bk) + 0.42 * m_bk

    # Apply subtle cavity AO darkening + soft socket-step shadow right under eye rim (BEFORE eye composite!)
    ao_shade = np.where(is_pincer > 0.5, 0.92 + 0.08 * np.clip(ao, 0.0, 1.0), 0.82 + 0.18 * np.clip(ao, 0.0, 1.0))
    ao_shade *= (1.0 - 0.20 * w_eye_step_ao)
    alb = alb * ao_shade[:, None]

    # 6) STRICTLY LAST: Mirror-Symmetric Matte-Satin Jet-Black Eye Frames & Solid Uniform Ice-White Lenses!
    m_ef = np.clip(w_eye_frame, 0.0, 1.0)
    alb = blend_layer(alb, eye_frame_col, m_ef)
    rough = rough * (1.0 - m_ef) + 0.42 * m_ef
    metal = metal * (1.0 - m_ef) + 0.04 * m_ef

    m_el = np.clip(w_eye_lens, 0.0, 1.0)
    alb = blend_layer(alb, eye_lens_col, m_el)
    rough = rough * (1.0 - m_el) + 0.08 * m_el
    metal = metal * (1.0 - m_el) + 0.0 * m_el

    # 100% solid, uniform cool ice-white/pale-cyan emissive glow across BOTH lenses!
    em_col = eye_emissive_col[None, :] * m_el[:, None]

    # Purity check inside strict inner eye lens cores (sd_el < -0.0008)
    lens_core_mask = (sd_el < -0.0008) & (eye_front_gate > 0.9)
    left_core = lens_core_mask & (uh < 0.0)
    right_core = lens_core_mask & (uh > 0.0)
    if left_core.any() and right_core.any():
        min_alb_L = float(alb[left_core].min())
        min_alb_R = float(alb[right_core].min())
        min_em_L = float(em_col[left_core].min())
        min_em_R = float(em_col[right_core].min())
        print(
            f"[paint] Eye purity check: L_core={left_core.sum()} R_core={right_core.sum()} "
            f"min_alb=(L:{min_alb_L:.3f}, R:{min_alb_R:.3f}) min_em=(L:{min_em_L:.3f}, R:{min_em_R:.3f})"
        )
        assert min_alb_L > 0.90 and min_alb_R > 0.90, "Non-solid pixel detected inside eye lens albedo!"
        assert min_em_L > 0.85 and min_em_R > 0.85, "Non-solid pixel detected inside eye lens emissive!"

    albedo_2d = np.zeros((h_img, w_img, 3), dtype=np.float32)
    rough_2d = np.full((h_img, w_img), 0.38, dtype=np.float32)
    metal_2d = np.zeros((h_img, w_img), dtype=np.float32)
    em_2d = np.zeros((h_img, w_img, 3), dtype=np.float32)
    albedo_2d[valid] = np.clip(alb, 0.0, 1.0)
    rough_2d[valid] = np.clip(rough, 0.05, 0.98)
    metal_2d[valid] = np.clip(metal, 0.0, 1.0)
    em_2d[valid] = np.clip(em_col, 0.0, 1.0)

    render_preview_sheet(pts, nrm, alb, em_col, ao, OUT_DIR / "mask_preview.png", is_body, hr, hu, hf)
    if preview_only:
        return

    # 7. Ultra-Sleek Tangent-Space Normal Map (strictly flat inside eye lenses, frames & socket rim!)
    print("[paint] Combining sleek micro-normals via RNM...")
    m_r_2d = np.zeros((h_img, w_img), dtype=np.float32); m_r_2d[valid] = m_r
    m_g_2d = np.zeros((h_img, w_img), dtype=np.float32); m_g_2d[valid] = m_g
    m_p_2d = np.zeros((h_img, w_img), dtype=np.float32); m_p_2d[valid] = is_pincer
    m_h_2d = np.zeros((h_img, w_img), dtype=np.float32); m_h_2d[valid] = np.clip(m_head, 0.0, 1.0)
    m_ec_2d = np.zeros((h_img, w_img), dtype=np.float32); m_ec_2d[valid] = w_eye_collar
    m_ef_2d = np.zeros((h_img, w_img), dtype=np.float32); m_ef_2d[valid] = m_ef
    m_el_2d = np.zeros((h_img, w_img), dtype=np.float32); m_el_2d[valid] = m_el

    n_base_2d = n_high_sleek * (1.0 - m_p_2d[..., None]) + n_high_pincer * m_p_2d[..., None]
    n_base_2d = n_base_2d * (1.0 - m_h_2d[..., None]) + n_high_head * m_h_2d[..., None]

    # Ultra-subtle micro-normals (silky machined surfaces, zero noise!)
    n_navy = rnm_combine(n_base_2d, weave_n_2d, strength=0.06)
    n_red = rnm_combine(n_base_2d, hex_n_2d, strength=0.04)
    n_gold = rnm_combine(n_base_2d, brush_n_2d, strength=0.06)

    w_r3 = m_r_2d[..., None]
    w_g3 = m_g_2d[..., None]
    n_final = n_navy * (1.0 - w_r3) + n_red * w_r3
    n_final = n_final * (1.0 - w_g3) + n_gold * w_g3

    # Very subtle crisp web-line recess (zero pale bright ridge next to black lines!)
    web_groove_2d = np.zeros((h_img, w_img), dtype=np.float32)
    web_groove_2d[valid] = 1.0 - web_geom * m_r * (1.0 - m_g) * (1.0 - w_eye_collar)
    web_n_2d = height_to_normal(web_groove_2d, valid_mask=valid, strength=0.14)
    n_final = rnm_combine(n_final, web_n_2d, strength=0.10)

    # STRICTLY LAST on normal map & AO map: flat socket collar, flat matte-satin frames & 100% flat lenses!
    flat_rgb = np.zeros_like(n_final)
    flat_rgb[..., 0] = 0.5
    flat_rgb[..., 1] = 0.5
    flat_rgb[..., 2] = 1.0
    n_final = n_final * (1.0 - 0.94 * m_ec_2d[..., None]) + flat_rgb * (0.94 * m_ec_2d[..., None])
    n_final = n_final * (1.0 - m_ef_2d[..., None]) + flat_rgb * m_ef_2d[..., None]
    n_final = n_final * (1.0 - m_el_2d[..., None]) + flat_rgb * m_el_2d[..., None]

    # Force clean AO = 1.0 inside eye lenses and >= 0.94 inside eye frames (zero sculpted crevice shadow!)
    ao_clean = ao_all.copy()
    ao_clean = np.maximum(ao_clean, 0.94 * m_ef_2d)
    ao_clean = ao_clean * (1.0 - m_el_2d) + 1.0 * m_el_2d

    maps_dir = OUT_DIR / "maps"
    saved = save_pbr_maps(
        maps_dir,
        albedo_2d,
        ao_clean,
        rough_2d,
        metal_2d,
        n_final,
        valid,
        emissive_rgb=em_2d,
        dilate_px=16,
        ao_lift=0.40,  # smooth clean AO grounding while keeping gold pincers bright!
    )
    # CRITICAL mipmap safety + pinhole closure: overwrite emissive.png with TIGHT 2 px gutter dilation
    # and fill any rasterized 1-px interior hole inside every eye island across ALL maps!
    em_tight = dilate_uv_map(np.clip(em_2d, 0.0, 1.0), valid, pixels=2, fill_value=(0.0, 0.0, 0.0))
    em_bin = em_tight.max(axis=-1) > 0.01
    em_holes = ndimage.binary_fill_holes(em_bin) & (~em_bin)
    n_holes = int(em_holes.sum())
    if n_holes > 0:
        print(f"[paint] Filling {n_holes} interior UV pinhole(s) inside eye lens island(s)")
        em_tight[em_holes] = eye_emissive_col
        for fname, fill_val in [
            ("albedo.png", np.round(eye_lens_col * 255.0).astype(np.uint8)),
            ("orm.png", np.array([255, int(round(0.08 * 255.0)), 0], dtype=np.uint8)),
            ("normal.png", np.array([128, 128, 255], dtype=np.uint8)),
        ]:
            fp = maps_dir / fname
            arr = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8).copy()
            arr[em_holes] = fill_val
            Image.fromarray(arr, mode="RGB").save(fp)
    em_final_bin = em_tight.max(axis=-1) > 0.01
    assert not (ndimage.binary_fill_holes(em_final_bin) & (~em_final_bin)).any(), "Eye emissive pinhole remains!"
    em_path = maps_dir / "emissive.png"
    Image.fromarray((np.clip(em_tight, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(em_path)
    em_px_valid = int(((em_2d.max(axis=-1) > 0.01) & valid).sum())
    em_px_dil = int(em_final_bin.sum())
    print(f"[paint] Tight emissive dilation (2px, holes filled={n_holes}): valid={em_px_valid} px -> dilated={em_px_dil} px")
    print(f"[paint] Saved PBR maps to {maps_dir}: {list(saved.keys())}")
    print(
        f"[paint] Stats: pincer={is_pincer.mean()*100:.1f}% red={m_r.mean()*100:.1f}% "
        f"gold={m_g.mean()*100:.1f}% dark_ti={m_md.mean()*100:.1f}% "
        f"eye_frame={m_ef.mean()*100:.3f}% eye_lens={m_el.mean()*100:.3f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    paint_iron_spider(preview_only=args.preview_only)


if __name__ == "__main__":
    main()
