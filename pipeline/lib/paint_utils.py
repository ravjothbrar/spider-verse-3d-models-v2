"""Reusable PBR texture synthesis, UV dilation, normal blending, and 3D SDF helpers.

All spatial maps loaded by ``load_baked`` are in glTF Y-up, +Z forward, Y=0
ground coordinates and aligned pixel-for-pixel with PNG image layout where
``row = 0`` is the top of the image (``v_gltf = 0``, ``v_blender = 1``).

Color conventions:
- ``albedo_rgb`` and ``emissive_rgb`` passed to ``save_pbr_maps`` are sRGB
  float32 arrays in ``[0, 1]`` (matching direct hex/artist palettes).
- ``normal_rgb`` arrays are OpenGL tangent-space normals encoded in ``[0, 1]``
  where ``(0.5, 0.5, 1.0)`` is flat ``(0, 0, +1)`` and ``+G`` points up
  (decreasing PNG row / increasing Blender V).
- ``orm.png`` packs linear ``R = 0.25 + 0.75 * ao``, ``G = roughness``,
  ``B = metallic``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage


def load_baked(char_dir: str | Path) -> dict[str, Any]:
    """Load all baked geometry/relief/normal/AO buffers for a character."""
    d = Path(char_dir)
    pos = np.load(d / "pos_map.npy").astype(np.float32, copy=False)
    normal_low = np.load(d / "normal_low.npy").astype(np.float32, copy=False)
    relief_fine = np.load(d / "relief_fine.npy").astype(np.float32, copy=False)
    relief_med = np.load(d / "relief_med.npy").astype(np.float32, copy=False)
    relief_coarse = np.load(d / "relief_coarse.npy").astype(np.float32, copy=False)
    valid = np.load(d / "valid_mask.npy").astype(bool, copy=False)

    normal_high = (
        np.asarray(Image.open(d / "normal_high.png").convert("RGB"), dtype=np.float32)
        / 255.0
    )
    ao = (
        np.asarray(Image.open(d / "ao.png").convert("L"), dtype=np.float32)
        / 255.0
    )

    valid_pts = pos[valid]
    if valid_pts.size == 0:
        raise ValueError(f"Empty valid_mask in {d}")
    bmin = valid_pts.min(axis=0).astype(np.float32)
    bmax = valid_pts.max(axis=0).astype(np.float32)
    size = (bmax - bmin).astype(np.float32)
    center = (0.5 * (bmin + bmax)).astype(np.float32)

    return {
        "pos": pos,
        "normal_low": normal_low,
        "relief_fine": relief_fine,
        "relief_med": relief_med,
        "relief_coarse": relief_coarse,
        "valid": valid,
        "normal_high": normal_high,
        "ao": ao,
        "bounds": {
            "min": bmin,
            "max": bmax,
            "size": size,
            "center": center,
            "height": float(size[1]),
        },
        "shape": valid.shape,
        "dir": d,
    }


def dilate_uv_map(
    arr: np.ndarray,
    valid_mask: np.ndarray,
    pixels: int | None = 16,
    fill_value: float | Sequence[float] | None = None,
) -> np.ndarray:
    """Nearest-neighbor dilate UV chart edges into gutter pixels.

    Uses ``scipy.ndimage.distance_transform_edt`` for speed and exact Euclidean
    nearest-texel propagation so mipmapping never bleeds black UV seams.
    """
    mask = np.asarray(valid_mask, dtype=bool)
    out = np.array(arr, copy=True)
    if mask.all():
        return out
    if not mask.any():
        return out

    dists, indices = ndimage.distance_transform_edt(
        ~mask, return_distances=True, return_indices=True
    )
    nearest_y, nearest_x = indices[0], indices[1]

    if pixels is None:
        fill_mask = ~mask
    else:
        fill_mask = (~mask) & (dists <= float(pixels))

    if out.ndim == 2:
        out[fill_mask] = out[nearest_y[fill_mask], nearest_x[fill_mask]]
        if fill_value is not None and pixels is not None:
            outside = (~mask) & (dists > float(pixels))
            out[outside] = fill_value
    elif out.ndim == 3:
        out[fill_mask] = out[nearest_y[fill_mask], nearest_x[fill_mask]]
        if fill_value is not None and pixels is not None:
            outside = (~mask) & (dists > float(pixels))
            out[outside] = np.asarray(fill_value, dtype=out.dtype)
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {out.shape}")

    return out


def _normalize_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(norm > eps, norm, 1.0)
    out = v / safe
    # Fallback flat tangent normal where length collapsed.
    if out.shape[-1] == 3:
        flat = np.zeros_like(out)
        flat[..., 2] = 1.0
        out = np.where(norm > eps, out, flat)
    return out.astype(np.float32, copy=False)


def decode_normal_map(n_rgb: np.ndarray) -> np.ndarray:
    """Convert ``[0, 1]`` RGB tangent normal texture to unit ``[-1, 1]`` vectors."""
    return _normalize_vec(np.asarray(n_rgb, dtype=np.float32) * 2.0 - 1.0)


def encode_normal_map(n_vec: np.ndarray) -> np.ndarray:
    """Convert ``[-1, 1]`` tangent normal vectors to ``[0, 1]`` RGB texture."""
    unit = _normalize_vec(np.asarray(n_vec, dtype=np.float32))
    return np.clip(unit * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)


def rnm_combine(
    n_base: np.ndarray,
    n_detail: np.ndarray,
    strength: float = 1.0,
    encoded: bool = True,
) -> np.ndarray:
    """Reoriented Normal Mapping (Barre-Brisebois & Hill) in tangent space.

    When ``encoded=True`` (default), inputs and output are ``[0, 1]`` RGB maps.
    When ``encoded=False``, inputs and output are ``[-1, 1]`` tangent vectors.
    """
    nb = decode_normal_map(n_base) if encoded else _normalize_vec(n_base)
    nd = decode_normal_map(n_detail) if encoded else _normalize_vec(n_detail)

    if strength != 1.0:
        nd = nd.copy()
        nd[..., 0] *= float(strength)
        nd[..., 1] *= float(strength)
        nd = _normalize_vec(nd)

    t = nb.copy()
    t[..., 2] += 1.0
    u = nd.copy()
    u[..., 0] = -u[..., 0]
    u[..., 1] = -u[..., 1]

    t_dot_u = np.sum(t * u, axis=-1, keepdims=True)
    t_z = np.maximum(t[..., 2:3], 1e-5)
    r = t * (t_dot_u / t_z) - u
    r = _normalize_vec(r)
    return encode_normal_map(r) if encoded else r


def height_to_normal(
    height: np.ndarray,
    valid_mask: np.ndarray | None = None,
    strength: float = 1.0,
) -> np.ndarray:
    """Convert a 2D height field in UV image space to an OpenGL tangent normal map.

    Note: PNG ``row`` increases downward (opposite to OpenGL ``+Y`` tangent V),
    so ``dH/dV_opengl = -dH/drow``. Boundary pixels adjacent to UV gutters are
    clamped flat to avoid chart-edge spikes.
    """
    h = np.asarray(height, dtype=np.float32)
    dh_drow = np.zeros_like(h)
    dh_dcol = np.zeros_like(h)
    dh_drow[1:-1, :] = 0.5 * (h[2:, :] - h[:-2, :])
    dh_dcol[:, 1:-1] = 0.5 * (h[:, 2:] - h[:, :-2])

    if valid_mask is not None:
        m = np.asarray(valid_mask, dtype=bool)
        interior_col = m.copy()
        interior_col[:, 1:-1] &= m[:, :-2] & m[:, 2:]
        interior_row = m.copy()
        interior_row[1:-1, :] &= m[:-2, :] & m[2:, :]
        dh_dcol = np.where(interior_col, dh_dcol, 0.0)
        dh_drow = np.where(interior_row, dh_drow, 0.0)

    nx = -dh_dcol * float(strength)
    ny = dh_drow * float(strength)  # -(-dh/drow) because OpenGL +Y is -row
    nz = np.ones_like(h)
    n = np.stack([nx, ny, nz], axis=-1)
    return encode_normal_map(n)


def triplanar_weights(normal: np.ndarray, sharpness: float = 4.0) -> np.ndarray:
    """Compute normalized triplanar blend weights ``(wx, wy, wz)`` from world normals."""
    w = np.power(np.abs(np.asarray(normal, dtype=np.float32)) + 1e-6, float(sharpness))
    w /= np.sum(w, axis=-1, keepdims=True)
    return w.astype(np.float32)


def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic vectorized integer 3D hash returning float32 in ``[0, 1)``."""
    s_term = np.uint32((int(seed) * 1274126177) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = (
            ix.astype(np.uint32) * np.uint32(374761393)
            + iy.astype(np.uint32) * np.uint32(668265263)
            + iz.astype(np.uint32) * np.uint32(2147483647)
            + s_term
        )
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = h ^ (h >> np.uint32(16))
    return (h & np.uint32(0x00FFFFFF)).astype(np.float32) / float(0x01000000)


def value_noise_3d(pos: np.ndarray, freq: float = 8.0, seed: int = 0) -> np.ndarray:
    """Smooth trilinear 3D value noise evaluated directly on world coordinates."""
    p = np.asarray(pos, dtype=np.float32) * float(freq)
    p0 = np.floor(p)
    f = p - p0
    u = f * f * (3.0 - 2.0 * f)
    ix = p0[..., 0].astype(np.int32)
    iy = p0[..., 1].astype(np.int32)
    iz = p0[..., 2].astype(np.int32)

    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)

    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux
    y0 = x00 + (x10 - x00) * uy
    y1 = x01 + (x11 - x01) * uy
    return (y0 + (y1 - y0) * uz).astype(np.float32)


def fbm_3d(
    pos: np.ndarray,
    freq: float = 8.0,
    octaves: int = 4,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    seed: int = 0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Multi-octave 3D fractional Brownian motion in ``[0, 1]`` (zero UV seams)."""
    shape = pos.shape[:-1]
    if valid_mask is not None:
        m = np.asarray(valid_mask, dtype=bool)
        pts = pos[m]
        acc = np.zeros(pts.shape[0], dtype=np.float32)
        amp = 1.0
        norm = 0.0
        cur_freq = float(freq)
        for i in range(int(octaves)):
            acc += amp * value_noise_3d(pts, cur_freq, seed + i * 31)
            norm += amp
            amp *= float(gain)
            cur_freq *= float(lacunarity)
        out = np.zeros(shape, dtype=np.float32)
        out[m] = acc / max(norm, 1e-6)
        return out

    acc = np.zeros(shape, dtype=np.float32)
    amp = 1.0
    norm = 0.0
    cur_freq = float(freq)
    for i in range(int(octaves)):
        acc += amp * value_noise_3d(pos, cur_freq, seed + i * 31)
        norm += amp
        amp *= float(gain)
        cur_freq *= float(lacunarity)
    return (acc / max(norm, 1e-6)).astype(np.float32)


def voronoi_3d(
    pos: np.ndarray,
    freq: float = 20.0,
    seed: int = 3,
    jitter: float = 0.85,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3D Worley/Voronoi noise returning ``(f1, f2_minus_f1, cell_id)``."""
    shape = pos.shape[:-1]
    if valid_mask is not None:
        m = np.asarray(valid_mask, dtype=bool)
        pts = pos[m]
    else:
        m = None
        pts = pos.reshape(-1, 3)

    p = pts.astype(np.float32) * float(freq)
    cell = np.floor(p).astype(np.int32)
    frac = p - cell.astype(np.float32)

    f1 = np.full(p.shape[0], 1e9, dtype=np.float32)
    f2 = np.full(p.shape[0], 1e9, dtype=np.float32)
    cid = np.zeros(p.shape[0], dtype=np.float32)
    j = float(jitter)
    off = 0.5 * (1.0 - j)

    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx = cell[:, 0] + dx
                ny = cell[:, 1] + dy
                nz = cell[:, 2] + dz
                rx = off + j * _hash3(nx, ny, nz, seed)
                ry = off + j * _hash3(nx, ny, nz, seed + 17)
                rz = off + j * _hash3(nx, ny, nz, seed + 53)
                d2 = (
                    (dx + rx - frac[:, 0]) ** 2
                    + (dy + ry - frac[:, 1]) ** 2
                    + (dz + rz - frac[:, 2]) ** 2
                )
                d = np.sqrt(d2)
                better1 = d < f1
                f2 = np.where(better1, f1, np.minimum(f2, d))
                f1 = np.where(better1, d, f1)
                cval = _hash3(nx, ny, nz, seed + 97)
                cid = np.where(better1, cval, cid)

    if m is not None:
        out_f1 = np.zeros(shape, dtype=np.float32)
        out_edge = np.zeros(shape, dtype=np.float32)
        out_cid = np.zeros(shape, dtype=np.float32)
        out_f1[m] = f1
        out_edge[m] = f2 - f1
        out_cid[m] = cid
        return out_f1, out_edge, out_cid

    return f1.reshape(shape), (f2 - f1).reshape(shape), cid.reshape(shape)


def _eval_triplanar(
    pos: np.ndarray,
    normal: np.ndarray,
    fn2d,
    sharpness: float = 6.0,
) -> np.ndarray:
    w = triplanar_weights(normal, sharpness=sharpness)
    px = fn2d(pos[..., 2], pos[..., 1])  # YZ plane
    py = fn2d(pos[..., 0], pos[..., 2])  # XZ plane
    pz = fn2d(pos[..., 0], pos[..., 1])  # XY plane
    return (w[..., 0] * px + w[..., 1] * py + w[..., 2] * pz).astype(np.float32)


def cloth_weave(
    pos: np.ndarray,
    normal: np.ndarray,
    freq: float = 180.0,
    warp_ratio: float = 0.5,
    strength: float = 1.0,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Triplanar basket/plain cloth weave returning ``(height, normal_rgb)``."""
    f = float(freq) * (2.0 * np.pi)
    wr = float(warp_ratio)

    def _weave_2d(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s_u = np.sin(u * f)
        s_v = np.sin(v * f)
        over_under = np.sin(u * f * 0.5) * np.sin(v * f * 0.5)
        warp = 0.5 + 0.5 * s_u
        weft = 0.5 + 0.5 * s_v
        mix = np.where(over_under >= 0.0, wr * warp + (1.0 - wr) * weft, wr * weft + (1.0 - wr) * warp)
        return np.clip(0.6 * mix + 0.2 * (warp * weft) + 0.1 * (over_under + 1.0), 0.0, 1.0)

    h = _eval_triplanar(pos, normal, _weave_2d, sharpness=5.0)
    n_rgb = height_to_normal(h, valid_mask=valid_mask, strength=strength * 1.4)
    return h, n_rgb


def _hex_edge_dist_2d(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance from hex cell edge and cell interior factor in 2D."""
    # Pointy-top hex lattice: basis (1, 0) and (0.5, sqrt(3)/2)
    s3 = np.float32(1.7320508)
    s = np.array([1.0, s3], dtype=np.float32)

    def _mod_hex(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hx = np.mod(x + 0.5 * s[0], s[0]) - 0.5 * s[0]
        hy = np.mod(y + 0.5 * s[1], s[1]) - 0.5 * s[1]
        return hx, hy

    ax, ay = _mod_hex(u, v)
    bx, by = _mod_hex(u - 0.5 * s[0], v - 0.5 * s[1])
    da = ax * ax + ay * ay
    db = bx * bx + by * by
    use_a = da < db
    gx = np.where(use_a, np.abs(ax), np.abs(bx))
    gy = np.where(use_a, np.abs(ay), np.abs(by))
    # Distance to hex border: 0.5 - max(dot(g, (0.5, sqrt(3)/2)), gx)
    c_dist = np.maximum(gx * 0.5 + gy * (s3 * 0.5), gx)
    edge_dist = np.maximum(0.5 - c_dist, 0.0)
    cell_r = np.sqrt(np.where(use_a, da, db))
    return edge_dist.astype(np.float32), cell_r.astype(np.float32)


def hex_mesh(
    pos: np.ndarray,
    normal: np.ndarray,
    freq: float = 120.0,
    line_width: float = 0.10,
    bevel: float = 0.06,
    strength: float = 1.0,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triplanar Spider-suit hex/honeycomb micro-pattern.

    Returns ``(height, cell_mask, edge_mask, normal_rgb)``.
    """
    f = float(freq)
    lw = float(line_width)
    bv = float(bevel)

    def _edge_2d(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        ed, _ = _hex_edge_dist_2d(u * f, v * f)
        return smoothstep(lw + bv, lw, ed)

    def _cell_2d(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        ed, _ = _hex_edge_dist_2d(u * f, v * f)
        return smoothstep(lw, lw + bv, ed)

    edge_mask = np.clip(_eval_triplanar(pos, normal, _edge_2d, sharpness=6.0), 0.0, 1.0)
    cell_mask = np.clip(_eval_triplanar(pos, normal, _cell_2d, sharpness=6.0), 0.0, 1.0)
    # Recessed seams, slightly pillowed cells.
    height = np.clip(0.15 + 0.85 * cell_mask, 0.0, 1.0).astype(np.float32)
    n_rgb = height_to_normal(height, valid_mask=valid_mask, strength=strength * 2.0)
    return height, cell_mask, edge_mask, n_rgb


def leather_grain(
    pos: np.ndarray,
    normal: np.ndarray,
    freq: float = 95.0,
    seed: int = 1,
    strength: float = 1.0,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """3D pebbled leather grain returning ``(height, normal_rgb)``."""
    _ = normal  # kept for uniform signature
    f1, edge, _ = voronoi_3d(pos, freq=freq, seed=seed, jitter=0.9, valid_mask=valid_mask)
    creases = smoothstep(0.0, 0.14, edge)
    pebble = 1.0 - np.clip(f1 * 1.15, 0.0, 1.0)
    micro = fbm_3d(pos, freq=freq * 2.2, octaves=2, seed=seed + 11, valid_mask=valid_mask)
    height = np.clip(0.55 * creases + 0.30 * pebble + 0.15 * micro, 0.0, 1.0).astype(np.float32)
    n_rgb = height_to_normal(height, valid_mask=valid_mask, strength=strength * 1.8)
    return height, n_rgb


def brushed_metal(
    pos: np.ndarray,
    normal: np.ndarray,
    freq: float = 180.0,
    stretch: float = 14.0,
    axis: Sequence[float] = (0.0, 1.0, 0.0),
    seed: int = 2,
    strength: float = 1.0,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Anisotropic 3D brushed-metal streaks returning ``(height, normal_rgb)``."""
    _ = normal
    ax = np.asarray(axis, dtype=np.float32)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-6)
    # Build orthonormal basis stretching noise along `axis`.
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(ax[0]) < 0.8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u = np.cross(ax, ref)
    u /= max(float(np.linalg.norm(u)), 1e-6)
    v = np.cross(ax, u)

    p_proj = np.stack(
        [
            np.tensordot(pos, u, axes=([-1], [0])),
            np.tensordot(pos, ax, axes=([-1], [0])) / max(float(stretch), 1e-3),
            np.tensordot(pos, v, axes=([-1], [0])),
        ],
        axis=-1,
    )
    h1 = fbm_3d(p_proj, freq=freq, octaves=3, seed=seed, valid_mask=valid_mask)
    h2 = fbm_3d(p_proj, freq=freq * 2.1, octaves=2, seed=seed + 7, valid_mask=valid_mask)
    height = np.clip(0.65 * h1 + 0.35 * h2, 0.0, 1.0).astype(np.float32)
    n_rgb = height_to_normal(height, valid_mask=valid_mask, strength=strength * 1.1)
    return height, n_rgb


def benday_halftone(
    pos: np.ndarray,
    normal: np.ndarray,
    freq: float = 95.0,
    radius: float = 0.32,
    dot_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Triplanar anti-aliased Spider-Verse Ben-Day halftone dots in ``[0, 1]``.

    If ``dot_mask`` (in ``[0, 1]``) is provided, dot radii modulate proportionally
    to ``sqrt(dot_mask)`` so dense areas grow into solid ink.
    """
    f = float(freq)
    inv_sqrt2 = np.float32(0.70710678)
    r_base = float(radius)
    if dot_mask is not None:
        r_eff = np.clip(np.asarray(dot_mask, dtype=np.float32), 0.0, 1.0)
        r_map = r_base * np.sqrt(r_eff)
    else:
        r_map = np.float32(r_base)

    def _dots_2d(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        # 45-degree rotated print screen grid.
        ru = (u - v) * inv_sqrt2 * f
        rv = (u + v) * inv_sqrt2 * f
        gu = np.mod(ru, 1.0) - 0.5
        gv = np.mod(rv, 1.0) - 0.5
        d = np.sqrt(gu * gu + gv * gv)
        return smoothstep(r_map + 0.06, r_map - 0.06, d)

    return np.clip(_eval_triplanar(pos, normal, _dots_2d, sharpness=5.0), 0.0, 1.0)


def graphite_hatching(
    pos: np.ndarray,
    normal: np.ndarray,
    freq: float = 115.0,
    angle_deg: float = 42.0,
    cross: bool = False,
    weight: float = 0.45,
) -> np.ndarray:
    """Triplanar sketchy ink/graphite hatch strokes in ``[0, 1]``."""
    f = float(freq)
    ang = np.deg2rad(float(angle_deg))
    ca, sa = np.float32(np.cos(ang)), np.float32(np.sin(ang))
    w = float(weight)

    def _lines_2d(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        jitter = 0.08 * np.sin((u * 13.0 + v * 17.0) * f * 0.12)
        coord1 = (ca * u + sa * v) * f + jitter
        wave1 = np.abs(np.mod(coord1, 1.0) - 0.5) * 2.0
        l1 = smoothstep(w + 0.14, np.maximum(w - 0.14, 0.0), wave1)
        if not cross:
            return l1
        coord2 = (-sa * u + ca * v) * f - jitter
        wave2 = np.abs(np.mod(coord2, 1.0) - 0.5) * 2.0
        l2 = smoothstep(w + 0.14, np.maximum(w - 0.14, 0.0), wave2)
        return np.maximum(l1, l2 * 0.85)

    return np.clip(_eval_triplanar(pos, normal, _lines_2d, sharpness=5.0), 0.0, 1.0)


def ink_splatter(
    pos: np.ndarray,
    normal: np.ndarray,
    freq: float = 20.0,
    density: float = 0.35,
    seed: int = 4,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Organic 3D ink-splatter mask in ``[0, 1]`` (zero UV seams)."""
    _ = normal
    n1 = fbm_3d(pos, freq=freq, octaves=3, seed=seed, valid_mask=valid_mask)
    f1, _, cid = voronoi_3d(pos, freq=freq * 1.4, seed=seed + 19, jitter=0.95, valid_mask=valid_mask)
    # Warped droplets modulated by low-frequency clustering.
    thresh = np.clip(0.18 + 0.42 * float(density) * n1, 0.05, 0.65)
    droplets = smoothstep(thresh + 0.05, thresh - 0.05, f1) * (cid < np.clip(density + 0.25, 0.0, 1.0))
    return np.clip(droplets, 0.0, 1.0).astype(np.float32)


def cavity_mask(
    relief_fine: np.ndarray,
    relief_med: np.ndarray,
    relief_coarse: np.ndarray | None = None,
    gain: float = 15000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive soft ``(raised, recessed)`` masks in ``[0, 1]`` from meter-scale relief buffers."""
    combined = 0.55 * relief_fine + 0.45 * relief_med
    if relief_coarse is not None:
        combined = 0.45 * relief_fine + 0.35 * relief_med + 0.20 * relief_coarse
    x = np.asarray(combined, dtype=np.float32) * float(gain)
    raised = np.clip(np.tanh(np.maximum(x, 0.0)), 0.0, 1.0)
    recessed = np.clip(np.tanh(np.maximum(-x, 0.0)), 0.0, 1.0)
    return raised.astype(np.float32), recessed.astype(np.float32)


def curvature_from_normals(
    normal_high: np.ndarray,
    valid_mask: np.ndarray,
    radius: int = 2,
) -> np.ndarray:
    """Estimate UV-space convexity/concavity in ``[-1, 1]`` from baked normals."""
    n = decode_normal_map(normal_high)
    r = max(int(radius), 1)
    gx = np.zeros(n.shape[:2], dtype=np.float32)
    gy = np.zeros(n.shape[:2], dtype=np.float32)
    gx[:, r:-r] = (n[:, 2 * r :, 0] - n[:, : -2 * r, 0]) * 0.5
    gy[r:-r, :] = (n[2 * r :, :, 1] - n[: -2 * r, :, 1]) * 0.5
    # OpenGL +Y points toward decreasing row index.
    div = gx - gy
    m = ndimage.binary_erosion(np.asarray(valid_mask, dtype=bool), iterations=r)
    return np.where(m, np.clip(np.tanh(div * 2.5), -1.0, 1.0), 0.0).astype(np.float32)


def smoothstep(
    edge0: float | np.ndarray,
    edge1: float | np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    """GLSL-style smoothstep supporting both ascending and descending edges."""
    e0 = np.asarray(edge0, dtype=np.float32)
    e1 = np.asarray(edge1, dtype=np.float32)
    denom = e1 - e0
    safe = np.where(np.abs(denom) > 1e-8, denom, np.where(denom >= 0.0, 1e-8, -1e-8))
    t = np.clip((np.asarray(x, dtype=np.float32) - e0) / safe, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def aa_mask(signed_dist: np.ndarray, width: float = 0.002) -> np.ndarray:
    """Anti-aliased interior mask (1 inside where ``signed_dist <= 0``)."""
    w = max(float(width), 1e-6)
    return smoothstep(w, -w, signed_dist)


def sdf_circle_2d(
    u: np.ndarray,
    v: np.ndarray,
    cu: float,
    cv: float,
    r: float,
) -> np.ndarray:
    """Signed distance to a 2D circle (negative inside)."""
    return (np.hypot(u - float(cu), v - float(cv)) - float(r)).astype(np.float32)


def sdf_ellipse_2d(
    u: np.ndarray,
    v: np.ndarray,
    cu: float,
    cv: float,
    rx: float,
    ry: float,
) -> np.ndarray:
    """Approximate Euclidean signed distance to a 2D ellipse (negative inside)."""
    dx = (u - float(cu)) / max(float(rx), 1e-6)
    dy = (v - float(cv)) / max(float(ry), 1e-6)
    k0 = np.hypot(dx, dy)
    return ((k0 - 1.0) * min(float(rx), float(ry))).astype(np.float32)


def sdf_box_2d(
    u: np.ndarray,
    v: np.ndarray,
    cu: float,
    cv: float,
    hx: float,
    hy: float,
    radius: float = 0.0,
) -> np.ndarray:
    """Signed distance to an axis-aligned rounded 2D box (negative inside)."""
    r = float(radius)
    qx = np.abs(u - float(cu)) - max(float(hx) - r, 0.0)
    qy = np.abs(v - float(cv)) - max(float(hy) - r, 0.0)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return (outside + inside - r).astype(np.float32)


def sdf_segment_2d(
    u: np.ndarray,
    v: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> np.ndarray:
    """Unsigned distance from ``(u, v)`` to line segment ``(x0, y0)-(x1, y1)``."""
    px = u - float(x0)
    py = v - float(y0)
    bx = float(x1 - x0)
    by = float(y1 - y0)
    denom = max(bx * bx + by * by, 1e-12)
    h = np.clip((px * bx + py * by) / denom, 0.0, 1.0)
    return np.hypot(px - bx * h, py - by * h).astype(np.float32)


def sdf_polygon_2d(
    u: np.ndarray,
    v: np.ndarray,
    pts: Sequence[tuple[float, float]],
) -> np.ndarray:
    """Exact signed distance to an arbitrary closed 2D polygon (negative inside)."""
    arr = np.asarray(pts, dtype=np.float32)
    n = arr.shape[0]
    if n < 3:
        raise ValueError("Polygon requires at least 3 vertices")
    uf = np.asarray(u, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    d2 = (uf - arr[0, 0]) ** 2 + (vf - arr[0, 1]) ** 2
    inside = np.zeros(uf.shape, dtype=bool)
    for i in range(n):
        j = (i - 1) % n
        ex = arr[j, 0] - arr[i, 0]
        ey = arr[j, 1] - arr[i, 1]
        wx = uf - arr[i, 0]
        wy = vf - arr[i, 1]
        denom = max(float(ex * ex + ey * ey), 1e-12)
        t = np.clip((wx * ex + wy * ey) / denom, 0.0, 1.0)
        bx = wx - ex * t
        by = wy - ey * t
        d2 = np.minimum(d2, bx * bx + by * by)

        c1 = vf >= arr[i, 1]
        c2 = vf < arr[j, 1]
        c3 = (ex * wy) > (ey * wx)
        flip = (c1 & c2 & c3) | ((~c1) & (~c2) & (~c3))
        inside ^= flip

    dist = np.sqrt(d2)
    return np.where(inside, -dist, dist).astype(np.float32)


def front_back_mask(
    normal_low: np.ndarray,
    axis: str = "z",
    sign: float = 1.0,
    threshold: float = 0.2,
    softness: float = 0.25,
) -> np.ndarray:
    """Directional mask from world normals (default ``+Z`` front chest/face)."""
    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    comp = normal_low[..., idx] * float(sign)
    return smoothstep(threshold - softness, threshold + softness, comp)


def hex_to_rgb(hex_color: str) -> np.ndarray:
    """Convert ``#RRGGBB`` string to float32 RGB triple in ``[0, 1]``."""
    s = hex_color.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Expected #RRGGBB color, got {hex_color!r}")
    return np.array(
        [int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32
    ) / 255.0


def blend_layer(
    base_rgb: np.ndarray,
    layer_rgb: np.ndarray | Sequence[float],
    mask: np.ndarray,
) -> np.ndarray:
    """Alpha-composite ``layer_rgb`` over ``base_rgb`` using ``mask`` in ``[0, 1]``."""
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    if m.ndim == base_rgb.ndim - 1:
        m = m[..., None]
    layer = np.asarray(layer_rgb, dtype=np.float32)
    return (base_rgb * (1.0 - m) + layer * m).astype(np.float32)


def save_pbr_maps(
    out_dir: str | Path,
    albedo_rgb: np.ndarray,
    ao: np.ndarray,
    roughness: np.ndarray,
    metallic: np.ndarray,
    normal_rgb: np.ndarray,
    valid_mask: np.ndarray,
    emissive_rgb: np.ndarray | None = None,
    dilate_px: int = 16,
    ao_lift: float = 0.25,
) -> dict[str, Path]:
    """Dilate UV seams and save PBR texture PNGs ready for ``package_glb.py``.

    Saves:
    - ``albedo.png`` (sRGB RGB)
    - ``orm.png`` (Linear RGB: ``R = ao_lift + (1 - ao_lift) * ao``, ``G = roughness``, ``B = metallic``)
    - ``normal.png`` (Linear RGB tangent-space OpenGL +Y normal)
    - ``emissive.png`` (sRGB RGB, only if ``emissive_rgb`` is provided)
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = np.asarray(valid_mask, dtype=bool)

    albedo = np.clip(np.asarray(albedo_rgb, dtype=np.float32), 0.0, 1.0)
    albedo = dilate_uv_map(albedo, m, pixels=dilate_px, fill_value=(0.0, 0.0, 0.0))

    ao_arr = np.clip(np.asarray(ao, dtype=np.float32), 0.0, 1.0)
    ao_lifted = float(ao_lift) + (1.0 - float(ao_lift)) * ao_arr
    rough = np.clip(np.asarray(roughness, dtype=np.float32), 0.02, 1.0)
    metal = np.clip(np.asarray(metallic, dtype=np.float32), 0.0, 1.0)
    orm = np.stack([ao_lifted, rough, metal], axis=-1)
    orm = dilate_uv_map(orm, m, pixels=dilate_px, fill_value=(1.0, 0.7, 0.0))

    norm_vec = decode_normal_map(normal_rgb)
    norm_vec = dilate_uv_map(norm_vec, m, pixels=dilate_px, fill_value=(0.0, 0.0, 1.0))
    norm_enc = encode_normal_map(norm_vec)

    saved: dict[str, Path] = {}
    p_alb = out / "albedo.png"
    Image.fromarray((np.clip(albedo, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(p_alb)
    saved["albedo"] = p_alb

    p_orm = out / "orm.png"
    Image.fromarray((np.clip(orm, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(p_orm)
    saved["orm"] = p_orm

    p_norm = out / "normal.png"
    Image.fromarray((np.clip(norm_enc, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(p_norm)
    saved["normal"] = p_norm

    if emissive_rgb is not None:
        em = np.clip(np.asarray(emissive_rgb, dtype=np.float32), 0.0, 1.0)
        em = dilate_uv_map(em, m, pixels=dilate_px, fill_value=(0.0, 0.0, 0.0))
        p_em = out / "emissive.png"
        Image.fromarray((np.clip(em, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(p_em)
        saved["emissive"] = p_em

    return saved
