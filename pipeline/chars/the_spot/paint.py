#!/usr/bin/env python3
"""Paint silky Across the Spider-Verse sketchbook-chalk & Vantablack PBR maps for the_spot.

Updated for the cleaned 2-component watertight bake (body + orb; tail, back floating
pieces, left-arm ladder bridge bars, and orb shards all removed in Wave 1).

Generates:
  - /home/antigravity/spider_pipeline/chars/the_spot/mask_preview.png
  - /home/antigravity/spider_pipeline/chars/the_spot/maps/{albedo,orm,normal,emissive}.png

All procedural patterns and portal masks are evaluated in 3D world space (zero UV seams).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

PIPELINE = Path("/home/antigravity/spider_pipeline")
sys.path.insert(0, str(PIPELINE / "lib"))
sys.path.insert(0, str(PIPELINE / "chars" / "the_spot"))

from paint_utils import (
    blend_layer,
    curvature_from_normals,
    decode_normal_map,
    dilate_uv_map,
    encode_normal_map,
    fbm_3d,
    graphite_hatching,
    height_to_normal,
    hex_to_rgb,
    load_baked,
    rnm_combine,
    save_pbr_maps,
    smoothstep,
    voronoi_3d,
)

BAKED_DIR = PIPELINE / "baked" / "the_spot"
CHAR_DIR = PIPELINE / "chars" / "the_spot"
MAPS_DIR = CHAR_DIR / "maps"


@dataclass(frozen=True)
class SpotDef:
    """3D oriented ellipsoid portal spot on the character's surface."""

    name: str
    center: tuple[float, float, float]
    normal: tuple[float, float, float]  # outward surface direction (normalized in code)
    up_hint: tuple[float, float, float]
    ru: float  # radius along tangent u (right/horizontal)
    rv: float  # radius along tangent v (up_hint projected)
    rn: float  # thickness along normal (controls wrap without punching through opposite side)
    n_gate: float = -0.05  # min dot(surface_normal, spot_normal)
    n_soft: float = 0.25
    warp: float = 0.18  # subtle organic brush-edge wobble
    droplets: float = 1.0  # satellite droplet strength
    rim_tint: float = 0.55  # subtle deep midnight ink border tint
    limb_x_range: tuple[float, float] | None = None
    limb_z_range: tuple[float, float] | None = None
    seed: int = 0


def smooth_masked(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized Gaussian smoothing strictly inside `mask` (zero UV-gutter bleed)."""
    w = mask.astype(np.float32)
    denom = ndimage.gaussian_filter(w, sigma=sigma)
    num = ndimage.gaussian_filter(np.where(mask, arr, 0.0).astype(np.float32), sigma=sigma)
    return np.where(mask, num / np.maximum(denom, 1e-6), 0.0).astype(np.float32)


def build_component_map(pos: np.ndarray, valid: np.ndarray, glb_path: Path) -> tuple[np.ndarray, int]:
    """Assign each valid UV texel to its exact welded geometric component ID (0=body, 1=orb)."""
    scene = trimesh.load(glb_path, force="mesh")
    mesh = scene if isinstance(scene, trimesh.Trimesh) else scene.dump(concatenate=True)
    qpos = np.round(mesh.vertices * 1e5).astype(np.int64)
    _, inv = np.unique(qpos, axis=0, return_inverse=True)
    w_faces = inv[mesh.faces]
    n = int(inv.max()) + 1
    parent = np.arange(n, dtype=np.int32)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for f in w_faces:
        a, b, c = find(int(f[0])), find(int(f[1])), find(int(f[2]))
        if a != b:
            parent[b] = a
        rc = find(c)
        if a != rc:
            parent[rc] = a

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    face_roots = roots[w_faces[:, 0]]
    uniq, counts = np.unique(face_roots, return_counts=True)
    order = np.argsort(-counts)
    remap = {int(uniq[idx]): i for i, idx in enumerate(order)}
    face_comp = np.array([remap[int(r)] for r in face_roots], dtype=np.int32)

    centroids = mesh.vertices[mesh.faces].mean(axis=1)
    tree = cKDTree(centroids)
    _, nn_idx = tree.query(pos[valid], k=1, workers=-1)
    comp_map = np.full(valid.shape, -1, dtype=np.int32)
    comp_map[valid] = face_comp[nn_idx]
    return comp_map, len(uniq)


# Spot layout aligned to the sculpted crater openings on the NEW cleaned 2-component mesh
# (verified via spot_align_check.png + probe coords).
# Coordinate frame: glTF Y-up, +Z forward, -X = character RIGHT (raised hand/orb), +X = character LEFT (fist).
# Kept 100% clear of cleaned tail-cut zone (x in [-0.04, 0.03], y in [0.40, 0.56], z < -0.015)
# and cleaned left-arm bridge zone (x in [0.09, 0.16], y in [0.64, 0.74]).
SPOTS: list[SpotDef] = [
    # 1. ICONIC FACE PORTAL — exact sculpted cavity fit, zero recessed-edge sliver!
    SpotDef(
        name="face_portal",
        center=(-0.010, 0.988, 0.072),
        normal=(-0.18, -0.08, 0.98),
        up_hint=(-0.36, 0.93, 0.0),
        ru=0.0320,
        rv=0.0465,
        rn=0.072,
        n_gate=-1.0,
        n_soft=0.10,
        warp=0.13,
        droplets=1.05,
        rim_tint=0.70,
        limb_z_range=(0.032, 0.160),
        seed=11,
    ),
    # 2. Right shoulder / trap top ridge (viewer's left)
    SpotDef(
        name="r_shoulder_top",
        center=(-0.088, 0.916, 0.004),
        normal=(-0.22, 0.85, 0.48),
        up_hint=(0.0, 0.0, -1.0),
        ru=0.025,
        rv=0.019,
        rn=0.038,
        n_gate=-0.05,
        n_soft=0.28,
        warp=0.22,
        droplets=1.00,
        seed=21,
    ),
    # 3. Right outer deltoid / upper bicep (viewer's left)
    SpotDef(
        name="r_upper_arm_outer",
        center=(-0.138, 0.848, 0.032),
        normal=(-0.22, 0.05, 0.97),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0175,
        rv=0.022,
        rn=0.038,
        n_gate=-0.20,
        n_soft=0.25,
        warp=0.21,
        droplets=1.05,
        limb_x_range=(-0.180, -0.115),
        seed=23,
    ),
    # 4. Right inner upper arm crease facing ribs (viewer's left)
    SpotDef(
        name="r_inner_arm",
        center=(-0.145, 0.785, 0.024),
        normal=(0.18, 0.0, 0.98),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0155,
        rv=0.023,
        rn=0.035,
        n_gate=-0.20,
        n_soft=0.25,
        warp=0.20,
        droplets=0.90,
        limb_x_range=(-0.178, -0.118),
        seed=27,
    ),
    # 5. Right bent forearm/elbow sculpted crater! (viewer's left)
    SpotDef(
        name="r_forearm_front",
        center=(-0.185, 0.728, 0.024),
        normal=(-0.58, 0.0, 0.81),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0205,
        rv=0.030,
        rn=0.038,
        n_gate=-0.30,
        n_soft=0.25,
        warp=0.19,
        droplets=0.90,
        limb_x_range=(-0.250, -0.152),
        seed=29,
    ),
    # 6. Upper chest right-of-center (viewer's left)
    SpotDef(
        name="chest_upper_r",
        center=(-0.036, 0.854, 0.056),
        normal=(-0.14, 0.12, 0.98),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.025,
        rv=0.024,
        rn=0.044,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.21,
        droplets=1.25,
        rim_tint=0.65,
        limb_z_range=(0.00, 0.15),
        seed=31,
    ),
    # 7. Upper chest left pec — bold hero spot (viewer's right)
    SpotDef(
        name="chest_upper_l",
        center=(0.061, 0.855, 0.060),
        normal=(0.12, 0.10, 0.99),
        up_hint=(0.15, 0.98, 0.0),
        ru=0.0285,
        rv=0.0275,
        rn=0.046,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.19,
        droplets=1.25,
        rim_tint=0.70,
        limb_x_range=(-0.01, 0.12),
        limb_z_range=(0.00, 0.15),
        seed=37,
    ),
    # 8. Mid-torso / upper-abs bold round spot (viewer's right)
    SpotDef(
        name="torso_mid_l",
        center=(0.045, 0.768, 0.068),
        normal=(0.06, 0.02, 0.99),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0275,
        rv=0.0265,
        rn=0.045,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.19,
        droplets=1.35,
        rim_tint=0.68,
        limb_x_range=(-0.02, 0.11),
        limb_z_range=(0.00, 0.15),
        seed=41,
    ),
    # 9. Sculpted HUGE right waist/hip flank crater (viewer's left)
    SpotDef(
        name="r_waist_crater",
        center=(-0.052, 0.658, 0.024),
        normal=(-0.72, -0.05, 0.69),
        up_hint=(0.08, 0.99, 0.0),
        ru=0.039,
        rv=0.042,
        rn=0.048,
        n_gate=-0.35,
        n_soft=0.25,
        warp=0.16,
        droplets=1.05,
        rim_tint=0.68,
        limb_x_range=(-0.110, -0.012),
        limb_z_range=(-0.050, 0.100),
        seed=43,
    ),
    # 10. Sculpted HUGE left hip lateral crater — exact crater_rims_zoom.png oval, pure 3D capsule (zero white interior wall, zero rear glute bowtie!)
    SpotDef(
        name="l_hip_crater",
        center=(0.114, 0.5915, -0.0045),
        normal=(1.0, 0.0, 0.0),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0320,
        rv=0.0355,
        rn=0.025,
        n_gate=-1.0,
        n_soft=0.10,
        warp=0.12,
        droplets=1.00,
        rim_tint=0.68,
        limb_x_range=(0.090, 0.140),
        limb_z_range=(-0.036, 0.030),
        seed=47,
    ),
    # 10b. Front-left hip portal wrap (+Z only, matches the spot.png Front 0° silhouette cleanly!)
    SpotDef(
        name="l_hip_front",
        center=(0.091, 0.589, 0.044),
        normal=(0.30, -0.06, 0.95),
        up_hint=(0.12, 0.99, 0.0),
        ru=0.029,
        rv=0.036,
        rn=0.032,
        n_gate=0.05,
        n_soft=0.12,
        warp=0.14,
        droplets=1.10,
        rim_tint=0.68,
        limb_x_range=(0.058, 0.130),
        limb_z_range=(0.014, 0.095),
        seed=49,
    ),
    # 11. Left outer upper arm (centered cleanly on front-outer bicep, clear of inner arm!)
    SpotDef(
        name="l_upper_arm_outer",
        center=(0.176, 0.774, 0.046),
        normal=(0.30, -0.04, 0.95),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.017,
        rv=0.0205,
        rn=0.032,
        n_gate=0.12,
        n_soft=0.12,
        warp=0.18,
        droplets=0.95,
        limb_x_range=(0.150, 0.215),
        seed=53,
    ),
    # 11b. Left mid-forearm front spot (centered cleanly on forearm front-outer face!)
    SpotDef(
        name="l_mid_forearm_front",
        center=(0.194, 0.622, 0.048),
        normal=(0.30, -0.02, 0.95),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0135,
        rv=0.0175,
        rn=0.032,
        n_gate=0.10,
        n_soft=0.25,
        warp=0.18,
        droplets=0.90,
        limb_x_range=(0.165, 0.225),
        seed=56,
    ),
    # 12. Left outer forearm / lower arm (centered cleanly on forearm front-outer face!)
    SpotDef(
        name="l_forearm_outer",
        center=(0.193, 0.540, 0.048),
        normal=(0.45, 0.0, 0.89),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0155,
        rv=0.020,
        rn=0.032,
        n_gate=0.10,
        n_soft=0.25,
        warp=0.18,
        droplets=0.90,
        limb_x_range=(0.165, 0.220),
        seed=59,
    ),
    # 12b. Subtle left wrist dot matching the spot.png
    SpotDef(
        name="l_wrist_dot",
        center=(0.189, 0.492, 0.060),
        normal=(0.25, 0.12, 0.96),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0085,
        rv=0.010,
        rn=0.026,
        n_gate=0.10,
        n_soft=0.25,
        warp=0.16,
        droplets=0.70,
        rim_tint=0.0,
        limb_x_range=(0.155, 0.225),
        seed=60,
    ),
    # 13. Right upper thigh front (matching ref)
    SpotDef(
        name="r_thigh_front",
        center=(-0.045, 0.515, 0.034),
        normal=(-0.12, 0.02, 0.99),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0215,
        rv=0.0255,
        rn=0.038,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.20,
        droplets=1.10,
        rim_tint=0.62,
        limb_x_range=(-0.100, 0.000),
        limb_z_range=(-0.012, 0.080),
        seed=61,
    ),
    # 14. Sculpted HUGE right outer thigh crater — exact crater_rims_zoom.png oval, pure 3D capsule!
    SpotDef(
        name="r_thigh_outer_crater",
        center=(-0.070, 0.471, 0.001),
        normal=(-1.0, 0.0, 0.0),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0295,
        rv=0.0255,
        rn=0.026,
        n_gate=-1.0,
        n_soft=0.10,
        warp=0.12,
        droplets=0.85,
        rim_tint=0.66,
        limb_x_range=(-0.110, -0.048),
        limb_z_range=(-0.028, 0.031),
        seed=67,
    ),
    # 15. Sculpted right outer knee/lower-thigh crater (seen in R-Leg Front & Left-X y=0.325..0.375)
    SpotDef(
        name="r_lower_thigh_crater",
        center=(-0.074, 0.351, 0.014),
        normal=(-0.74, 0.05, 0.67),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0235,
        rv=0.0295,
        rn=0.035,
        n_gate=-1.0,
        n_soft=0.10,
        warp=0.14,
        droplets=0.85,
        limb_x_range=(-0.130, -0.042),
        seed=71,
    ),
    # 16. Right mid-shin front spot (matching ref)
    SpotDef(
        name="r_shin_front",
        center=(-0.085, 0.218, 0.028),
        normal=(-0.20, 0.0, 0.98),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0185,
        rv=0.0235,
        rn=0.032,
        n_gate=-0.05,
        n_soft=0.12,
        warp=0.18,
        droplets=0.95,
        limb_x_range=(-0.140, -0.040),
        seed=73,
    ),
    # 17. Sculpted right ankle crater (seen in R-Leg Front y=0.075..0.125)
    SpotDef(
        name="r_ankle_crater",
        center=(-0.108, 0.098, 0.036),
        normal=(-0.55, 0.16, 0.82),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.020,
        rv=0.026,
        rn=0.032,
        n_gate=-1.0,
        n_soft=0.10,
        warp=0.14,
        droplets=0.80,
        limb_x_range=(-0.160, -0.075),
        seed=79,
    ),
    # 18. Sculpted HUGE left outer thigh crater — exact crater_rims_zoom.png oval, pure 3D capsule!
    SpotDef(
        name="l_thigh_outer_crater",
        center=(0.105, 0.433, -0.004),
        normal=(1.0, 0.0, 0.0),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0285,
        rv=0.0370,
        rn=0.026,
        n_gate=-1.0,
        n_soft=0.10,
        warp=0.12,
        droplets=0.85,
        rim_tint=0.68,
        limb_x_range=(0.080, 0.130),
        limb_z_range=(-0.032, 0.026),
        seed=83,
    ),
    # 19. Sculpted left knee front/inner crater — FIXED center/normal (previously missed!)
    SpotDef(
        name="l_knee_crater",
        center=(0.077, 0.311, 0.015),
        normal=(-0.52, 0.02, 0.85),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.024,
        rv=0.032,
        rn=0.038,
        n_gate=-0.45,
        n_soft=0.25,
        warp=0.15,
        droplets=0.95,
        rim_tint=0.62,
        limb_x_range=(0.035, 0.100),
        limb_z_range=(-0.016, 0.070),
        seed=89,
    ),
    # 20. Sculpted left lower shin outer-front crater (expanded slightly to cover back oval rim)
    SpotDef(
        name="l_shin_crater",
        center=(0.107, 0.216, 0.003),
        normal=(0.92, -0.06, 0.38),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.027,
        rv=0.026,
        rn=0.036,
        n_gate=-0.40,
        n_soft=0.25,
        warp=0.15,
        droplets=0.85,
        limb_x_range=(0.070, 0.138),
        seed=97,
    ),
    # === 360° BACK & SIDE BALANCE SPOTS (asymmetric Spider-Verse constellation!) ===
    # 21. Upper back right shoulder blade
    SpotDef(
        name="back_scapula_r",
        center=(-0.068, 0.873, -0.082),
        normal=(-0.34, 0.12, -0.93),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0205,
        rv=0.0215,
        rn=0.044,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.21,
        droplets=1.25,
        rim_tint=0.66,
        limb_z_range=(-0.160, -0.040),
        seed=101,
    ),
    # 22. Upper back center-left (BOLD hero back portal)
    SpotDef(
        name="back_upper_l",
        center=(0.052, 0.844, -0.082),
        normal=(0.24, 0.10, -0.97),
        up_hint=(0.2, 0.98, 0.0),
        ru=0.0305,
        rv=0.0315,
        rn=0.044,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.20,
        droplets=1.30,
        rim_tint=0.72,
        limb_z_range=(-0.160, -0.040),
        seed=103,
    ),
    # 22b. Small asymmetric right-rib blotch
    SpotDef(
        name="back_rib_r_small",
        center=(-0.086, 0.785, -0.056),
        normal=(-0.22, -0.18, -0.96),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0125,
        rv=0.0145,
        rn=0.036,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.22,
        droplets=1.35,
        rim_tint=0.0,
        limb_x_range=(-0.125, -0.045),
        limb_z_range=(-0.150, -0.025),
        seed=105,
    ),
    # 22c. Small asymmetric left-lat / shoulder-blade blotch
    SpotDef(
        name="back_shoulder_l_small",
        center=(0.095, 0.774, -0.072),
        normal=(0.22, -0.10, -0.97),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0145,
        rv=0.0165,
        rn=0.036,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.22,
        droplets=1.30,
        rim_tint=0.0,
        limb_x_range=(0.045, 0.125),
        limb_z_range=(-0.150, -0.025),
        seed=106,
    ),
    # 23. Mid-back shifted right (breaks vertical stack with back_upper_l & back_lower_l!)
    SpotDef(
        name="back_mid_r",
        center=(-0.056, 0.716, -0.056),
        normal=(-0.45, -0.20, -0.87),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0185,
        rv=0.020,
        rn=0.040,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.21,
        droplets=1.25,
        rim_tint=0.60,
        limb_x_range=(-0.115, -0.010),
        limb_z_range=(-0.150, -0.025),
        seed=107,
    ),
    # 24. Lower back / flank left (kept well above cleaned tail/bridge zones!)
    SpotDef(
        name="back_lower_l",
        center=(0.050, 0.645, -0.050),
        normal=(0.18, -0.05, -0.98),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0225,
        rv=0.024,
        rn=0.038,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.20,
        droplets=1.20,
        rim_tint=0.66,
        limb_x_range=(0.005, 0.105),
        limb_z_range=(-0.140, -0.020),
        seed=109,
    ),
    # 25. Back of right upper arm / shoulder
    SpotDef(
        name="r_arm_back",
        center=(-0.118, 0.870, -0.054),
        normal=(-0.50, -0.02, -0.87),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0195,
        rv=0.0235,
        rn=0.034,
        n_gate=-0.05,
        n_soft=0.25,
        warp=0.19,
        droplets=0.85,
        limb_x_range=(-0.180, -0.090),
        limb_z_range=(-0.115, -0.005),
        seed=127,
    ),
    # 26. Back of right forearm
    SpotDef(
        name="r_forearm_back",
        center=(-0.184, 0.785, 0.008),
        normal=(-0.22, 0.10, -0.97),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0145,
        rv=0.019,
        rn=0.028,
        n_gate=-0.05,
        n_soft=0.25,
        warp=0.19,
        droplets=0.80,
        limb_x_range=(-0.240, -0.155),
        limb_z_range=(-0.080, 0.025),
        seed=131,
    ),
    # 27. Back of left upper arm / triceps (centered cleanly on triceps, clear of cleaned waist bridge!)
    SpotDef(
        name="l_arm_back",
        center=(0.183, 0.733, -0.012),
        normal=(0.20, -0.02, -0.98),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.016,
        rv=0.020,
        rn=0.034,
        n_gate=0.05,
        n_soft=0.25,
        warp=0.18,
        droplets=0.80,
        limb_x_range=(0.155, 0.220),
        limb_z_range=(-0.095, 0.025),
        seed=137,
    ),
    # 28. Back of left calf (staggered lower asymmetrically)
    SpotDef(
        name="l_calf_back",
        center=(0.090, 0.214, -0.028),
        normal=(0.08, -0.10, -0.99),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0195,
        rv=0.0235,
        rn=0.032,
        n_gate=0.0,
        n_soft=0.25,
        warp=0.19,
        droplets=0.95,
        limb_x_range=(0.050, 0.130),
        limb_z_range=(-0.080, 0.000),
        seed=139,
    ),
    # 29. Sculpted back-right-knee crater! (EXACT crater_rims_zoom.png circle, pure 3D capsule n_gate=-1.0!)
    SpotDef(
        name="r_back_knee_crater",
        center=(-0.051, 0.3485, -0.020),
        normal=(-0.18, 0.22, -0.96),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0235,
        rv=0.0245,
        rn=0.032,
        n_gate=-1.0,
        n_soft=0.10,
        warp=0.12,
        droplets=0.85,
        rim_tint=0.60,
        limb_x_range=(-0.076, -0.024),
        limb_z_range=(-0.060, 0.004),
        seed=149,
    ),
    # 30. Tiny iconic satellite dots matching the spot.png chest/ab/thigh clusters
    SpotDef(
        name="chest_dot_r",
        center=(-0.018, 0.828, 0.062),
        normal=(-0.08, 0.05, 0.99),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0055,
        rv=0.0055,
        rn=0.028,
        n_gate=0.10,
        n_soft=0.25,
        warp=0.14,
        droplets=0.0,
        rim_tint=0.0,
        seed=151,
    ),
    SpotDef(
        name="ab_dot_1",
        center=(0.084, 0.758, 0.054),
        normal=(0.30, 0.0, 0.95),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0052,
        rv=0.0048,
        rn=0.028,
        n_gate=0.10,
        n_soft=0.25,
        warp=0.14,
        droplets=0.0,
        rim_tint=0.0,
        seed=157,
    ),
    SpotDef(
        name="ab_dot_2",
        center=(0.090, 0.742, 0.050),
        normal=(0.32, 0.0, 0.95),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0038,
        rv=0.0038,
        rn=0.028,
        n_gate=0.10,
        n_soft=0.25,
        warp=0.14,
        droplets=0.0,
        rim_tint=0.0,
        seed=163,
    ),
    SpotDef(
        name="r_thigh_dot",
        center=(-0.064, 0.398, 0.028),
        normal=(-0.30, 0.0, 0.95),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.0085,
        rv=0.0080,
        rn=0.028,
        n_gate=0.0,
        n_soft=0.25,
        warp=0.16,
        droplets=0.0,
        rim_tint=0.0,
        seed=167,
    ),
    SpotDef(
        name="r_leg_lower_back_dot",
        center=(-0.072, 0.145, -0.026),
        normal=(-0.35, 0.0, -0.94),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.011,
        rv=0.012,
        rn=0.028,
        n_gate=0.0,
        n_soft=0.25,
        warp=0.18,
        droplets=0.6,
        rim_tint=0.0,
        seed=173,
    ),
    # 31. Back of left thigh — strictly kept on outer/mid left thigh, clear of right-thigh tail cut!
    SpotDef(
        name="l_thigh_back_spot",
        center=(0.072, 0.491, -0.030),
        normal=(0.0, -0.03, -0.99),
        up_hint=(0.0, 1.0, 0.0),
        ru=0.021,
        rv=0.025,
        rn=0.032,
        n_gate=0.0,
        n_soft=0.25,
        warp=0.18,
        droplets=0.95,
        rim_tint=0.60,
        limb_x_range=(0.038, 0.105),
        limb_z_range=(-0.095, -0.005),
        seed=179,
    ),
]


def eval_spot_field(
    pos: np.ndarray,
    nrm: np.ndarray,
    body_mask: np.ndarray,
    noise_lo: np.ndarray,
    noise_hi: np.ndarray,
    drop_f1: np.ndarray,
    drop_cid: np.ndarray,
    spots: list[SpotDef],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute razor-sharp ink-splatter spot coverage, crisp edge kiss, micro droplets, and rim mask."""
    shape = pos.shape[:-1]
    spot_mask = np.zeros(shape, dtype=np.float32)
    fringe_mask = np.zeros(shape, dtype=np.float32)
    drop_mask = np.zeros(shape, dtype=np.float32)
    core_depth = np.zeros(shape, dtype=np.float32)

    pts = pos[body_mask]
    nv = nrm[body_mask]
    nlo = noise_lo[body_mask]
    nhi = noise_hi[body_mask]
    df1 = drop_f1[body_mask]
    dcid = drop_cid[body_mask]

    sm = np.zeros(pts.shape[0], dtype=np.float32)
    fm = np.zeros(pts.shape[0], dtype=np.float32)
    dm = np.zeros(pts.shape[0], dtype=np.float32)
    cm = np.zeros(pts.shape[0], dtype=np.float32)

    for s in spots:
        c = np.array(s.center, dtype=np.float32)
        sn = np.array(s.normal, dtype=np.float32)
        sn /= max(float(np.linalg.norm(sn)), 1e-6)
        up = np.array(s.up_hint, dtype=np.float32)
        u_ax = np.cross(up, sn)
        un = float(np.linalg.norm(u_ax))
        if un < 1e-5:
            u_ax = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float32), sn)
            un = float(np.linalg.norm(u_ax))
        u_ax /= un
        v_ax = np.cross(sn, u_ax)

        pad = max(s.ru, s.rv, s.rn) * 2.10 + 0.015
        rel = pts - c
        cand = (
            (np.abs(rel[:, 0]) < pad)
            & (np.abs(rel[:, 1]) < pad)
            & (np.abs(rel[:, 2]) < pad)
        )
        if s.limb_x_range is not None:
            cand &= (pts[:, 0] >= s.limb_x_range[0]) & (pts[:, 0] <= s.limb_x_range[1])
        if s.limb_z_range is not None:
            cand &= (pts[:, 2] >= s.limb_z_range[0]) & (pts[:, 2] <= s.limb_z_range[1])
        if not cand.any():
            continue

        rc = rel[cand]
        nc = nv[cand]
        nl = nlo[cand]
        nh = nhi[cand]
        f1c = df1[cand]
        cidc = dcid[cand]

        du = rc @ u_ax
        dv = rc @ v_ax
        dn = rc @ sn

        slab = smoothstep(s.rn, s.rn * 0.65, np.abs(dn))
        if s.n_gate <= -0.95:
            ng = np.ones_like(slab)
        else:
            ng = smoothstep(s.n_gate - s.n_soft, s.n_gate + s.n_soft, nc @ sn)
        guard = smoothstep(0.22, 0.72, slab * ng)

        # Smooth organic India-ink blotch with delicate brush wobble (zero jagged sawtooth noise!)
        seed_off = float(s.seed) * 0.37
        w_u = (nl - 0.5) * 0.42 + 0.10 * np.sin((dv / s.rv) * 2.1 + seed_off)
        w_v = (nh - 0.5) * 0.32 + 0.09 * np.cos((du / s.ru) * 2.3 - seed_off * 1.4)
        du_w = du / s.ru + s.warp * w_u
        dv_w = dv / s.rv + s.warp * w_v
        r_warp = np.sqrt(du_w ** 2 + dv_w ** 2)

        ang = np.arctan2(dv / s.rv, du / s.ru)
        asym_lobe = 0.08 * np.sin(ang + seed_off) + 0.06 * np.cos(ang * 2.0 - seed_off * 1.9)
        wobble = s.warp * (asym_lobe + (nl - 0.5) * 0.95 + (nh - 0.5) * 0.52)
        r_eff = r_warp - wobble

        # Razor-sharp anti-aliased liquid-ink perimeter (crisp at 2048px, zero blur or pixel steps!)
        edge = smoothstep(1.008, 0.980, r_eff) * guard
        # Ultra-thin dry-ink edge kiss (prevents white halo aliasing without grey smudge)
        fringe = smoothstep(1.024, 0.996, r_eff) * (1.0 - edge) * guard

        # Crisp clustered India-ink satellite droplets & micro dots matching the spot.png
        if s.droplets > 0.0:
            splash_dir = seed_off * 2.7
            ang_bias = 0.58 + 0.42 * np.cos(ang - splash_dir)
            ring = smoothstep(0.97, 1.03, r_eff) * smoothstep(1.66, 1.12, r_eff)
            rad_th = np.clip((0.26 - 0.11 * np.maximum(r_eff - 1.0, 0.0)) * (0.85 + 0.28 * ang_bias), 0.09, 0.32)
            cid_shift = np.mod(cidc + (s.seed % 97) * 0.0103, 1.0)
            drop = (
                smoothstep(rad_th + 0.015, rad_th - 0.012, f1c)
                * (cid_shift < np.clip(0.34 * s.droplets * ang_bias, 0.0, 0.60))
                * ring
                * guard
            )
            speck_ring = smoothstep(0.98, 1.02, r_eff) * smoothstep(1.36, 1.05, r_eff)
            speck = smoothstep(0.67, 0.71, nh) * (nl > 0.42) * speck_ring * guard
            drop = np.maximum(drop, speck)
        else:
            drop = np.zeros_like(edge)

        # Interior core depth mask (1 inside void hole, fading near rim)
        core = smoothstep(0.97, 0.72, r_eff) * edge * (1.0 if s.rim_tint > 0.0 else 1.0)
        # Store rim_tint weight inversely through core_depth only where spot is portal-sized
        sm[cand] = np.maximum(sm[cand], edge)
        fm[cand] = np.maximum(fm[cand], fringe)
        dm[cand] = np.maximum(dm[cand], drop)
        if s.rim_tint > 0.0:
            cm[cand] = np.maximum(cm[cand], core * s.rim_tint)
        else:
            # Tiny flat dots stay pure #020204 with zero rim tint
            cm[cand] = np.maximum(cm[cand], edge * 0.0)

    spot_mask[body_mask] = sm
    fringe_mask[body_mask] = fm
    drop_mask[body_mask] = dm
    core_depth[body_mask] = cm
    return spot_mask, fringe_mask, drop_mask, core_depth


def render_mask_preview(
    pos: np.ndarray,
    nrm: np.ndarray,
    valid: np.ndarray,
    albedo: np.ndarray,
    out_path: Path,
) -> None:
    """Fast orthographic 3D preview of painted albedo before launching Blender Cycles."""
    from diag_coords import render_ortho_panel

    pts = pos[valid]
    nv = nrm[valid]
    alb = albedo[valid]

    def lit(ld: np.ndarray) -> np.ndarray:
        l = ld / np.linalg.norm(ld)
        nd = 0.52 + 0.48 * np.clip(nv @ l, 0.0, 1.0)
        return np.clip(alb * nd[:, None], 0.0, 1.0)

    panels = [
        render_ortho_panel(pts, nv, lit(np.array([0.2, 0.3, 1.0])), 0, 1, 2, +1.0, +1.0, (-0.38, 0.27), (0.00, 1.13), "Front +Z (Paint)", "X", "Y", 480, 640, 0.10),
        render_ortho_panel(pts, nv, lit(np.array([-0.2, 0.3, -1.0])), 0, 1, 2, -1.0, -1.0, (-0.27, 0.38), (0.00, 1.13), "Back -Z (Paint)", "X", "Y", 480, 640, 0.10),
        render_ortho_panel(pts, nv, lit(np.array([1.0, 0.3, 0.2])), 2, 1, 0, -1.0, +1.0, (-0.20, 0.26), (0.00, 1.13), "Right +X (Paint)", "Z", "Y", 480, 640, 0.10),
        render_ortho_panel(pts, nv, lit(np.array([-1.0, 0.3, 0.2])), 2, 1, 0, +1.0, -1.0, (-0.26, 0.20), (0.00, 1.13), "Left -X (Paint)", "Z", "Y", 480, 640, 0.10),
        render_ortho_panel(pts, nv, lit(np.array([0.1, 0.2, 1.0])), 0, 1, 2, +1.0, +1.0, (-0.09, 0.06), (0.90, 1.08), "Head Closeup", "X", "Y", 480, 640, 0.02),
    ]
    pw, ph = panels[0].size
    sheet = Image.new("RGB", (pw * 5, ph), (16, 18, 24))
    for i, im in enumerate(panels):
        sheet.paste(im, (i * pw, 0))
    sheet.save(out_path)
    print(f"[paint] Saved preview: {out_path} ({sheet.size})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()

    print("[paint] Loading cleaned baked buffers for the_spot...")
    b = load_baked(BAKED_DIR)
    pos = b["pos"]
    nrm_low = b["normal_low"]
    nrm_high = b["normal_high"]
    ao = b["ao"]
    rf = b["relief_fine"]
    rm = b["relief_med"]
    valid = b["valid"]

    comp_map, n_comps = build_component_map(pos, valid, BAKED_DIR / "lowpoly_uv.glb")
    if n_comps != 2:
        raise RuntimeError(f"Expected 2 cleaned components (body + orb), found {n_comps}")
    body_mask = valid & (comp_map == 0)
    orb_mask = valid & (comp_map == 1)

    x = pos[..., 0]
    y = pos[..., 1]
    z = pos[..., 2]

    # Soft region weights covering ONLY normal-smoothing over the cleaned tail & bridge cut patches
    # (ZERO dark smudges or paint decals placed here — kept 100% silky chalk-white!).
    tail_patch = (
        body_mask
        & (x > -0.058)
        & (x < 0.032)
        & (y > 0.36)
        & (y < 0.56)
        & (z < -0.008)
    )
    bridge_patch = (
        body_mask
        & (x > 0.075)
        & (x < 0.165)
        & (y > 0.61)
        & (y < 0.76)
    )
    clean_patch_w = ndimage.gaussian_filter((tail_patch | bridge_patch).astype(np.float32), sigma=3.0)
    clean_patch_w = np.clip(clean_patch_w * 1.4, 0.0, 1.0) * body_mask

    print("[paint] Computing 3D procedural noise & silky sketchbook shading...")
    noise_paper = fbm_3d(pos, freq=20.0, octaves=3, seed=7, valid_mask=valid)
    noise_fine = fbm_3d(pos, freq=165.0, octaves=2, seed=13, valid_mask=valid)
    noise_lo = fbm_3d(pos, freq=38.0, octaves=3, seed=29, valid_mask=valid)
    noise_hi = fbm_3d(pos, freq=118.0, octaves=3, seed=43, valid_mask=valid)
    drop_f1, _, drop_cid = voronoi_3d(pos, freq=118.0, seed=71, jitter=0.90, valid_mask=valid)

    # Normalized masked AO smoothing (eliminates gutter bleed & scan pitting!)
    ao_smooth = smooth_masked(ao, body_mask, sigma=2.4)
    # Soften any residual AO shadow inside the cleaned tail/bridge cut zones
    ao_body = np.where(body_mask, np.maximum(ao_smooth, 0.78 * clean_patch_w), ao_smooth)
    ao_body = np.clip(ao_body, 0.0, 1.0)

    # === 1. SILKY SMOOTH SPIDER-VERSE CHALK-WHITE BODY (#F1F2F4 - #F7F8FA) ===
    col_paper_hi = hex_to_rgb("#F7F8FA")
    col_paper_mid = hex_to_rgb("#F1F2F4")
    col_paper_cool = hex_to_rgb("#E1E5ED")
    col_slate_ao = hex_to_rgb("#C9D0DE")
    col_graphite = hex_to_rgb("#666F80")
    col_graphite_dark = hex_to_rgb("#464E5D")
    col_blue_sketch = hex_to_rgb("#9EB0CC")

    # Luminous clean chalk base with whisper-soft paper wash (zero mottled mud!)
    alb = blend_layer(
        np.broadcast_to(col_paper_hi, pos.shape).copy(),
        col_paper_mid,
        smoothstep(0.32, 0.76, noise_paper) * 0.60,
    )

    # Clean volumetric plane shading across all 360° (soft cool-slate undersides & side planes)
    down_shade = smoothstep(0.15, -0.78, nrm_low[..., 1]) * 0.34
    side_shade = smoothstep(0.42, 0.96, np.abs(nrm_low[..., 0])) * 0.14
    ao_soft = np.clip(1.0 - smoothstep(0.35, 0.94, ao_body), 0.0, 1.0)
    ao_deep = np.clip(1.0 - smoothstep(0.12, 0.56, ao_body), 0.0, 1.0)
    # Keep cleaned tail & arm-bridge patches extra luminous and smooth!
    ao_soft *= (1.0 - 0.65 * clean_patch_w)
    ao_deep *= (1.0 - 0.85 * clean_patch_w)

    alb = blend_layer(alb, col_paper_cool, np.clip(down_shade + side_shade + ao_soft * 0.52, 0.0, 0.72))
    alb = blend_layer(alb, col_slate_ao, np.clip(ao_deep * 0.58 + ao_soft * 0.20, 0.0, 0.62))

    # === 2. EVALUATE 3D VANTABLACK PORTALS FIRST (so contour lines never collide with crater rims) ===
    print("[paint] Evaluating razor-sharp 3D ink-splatter portal spots...")
    spot_mask, fringe_mask, drop_mask, core_depth = eval_spot_field(
        pos, nrm_low, body_mask, noise_lo, noise_hi, drop_f1, drop_cid, SPOTS
    )
    ink_total = np.clip(np.maximum(spot_mask, drop_mask), 0.0, 1.0)
    spot_clear = ndimage.gaussian_filter((spot_mask > 0.05).astype(np.float32), sigma=3.5)
    spot_clear = np.clip(spot_clear * 1.5, 0.0, 1.0)

    # Clean tasteful hand-drawn graphite contour lines (heavily smoothed so scan noise vanishes!)
    curv = curvature_from_normals(nrm_high, body_mask, radius=3)
    curv_smooth = smooth_masked(curv, body_mask, sigma=1.8)
    rf_smooth = smooth_masked(rf, body_mask, sigma=1.8)
    rm_smooth = smooth_masked(rm, body_mask, sigma=2.2)

    crease = np.clip(
        smoothstep(-0.14, -0.44, curv_smooth) * 0.64
        + smoothstep(-0.000010, -0.000046, rf_smooth + 0.60 * rm_smooth) * 0.48,
        0.0,
        1.0,
    )
    # Taper strokes organically & suppress on cleaned cut patches and crater rims
    crease *= (smoothstep(0.32, 0.72, noise_paper) * 0.36 + 0.64)
    crease *= (1.0 - clean_patch_w) * (1.0 - spot_clear * 0.90)
    anat_boost = (
        smoothstep(0.95, 0.90, y) * smoothstep(0.76, 0.82, y) * 0.24  # collarbones/pecs
        + smoothstep(0.42, 0.34, y) * smoothstep(0.24, 0.30, y) * 0.22  # knees
        + smoothstep(0.55, 0.45, y) * smoothstep(0.34, 0.42, y) * (np.abs(x) > 0.13) * 0.26  # left fist
    )
    # Clean silky graphite contour lines ONLY (no dusty/boxy cross-hatch noise on chest/clavicles!)
    alb = blend_layer(alb, col_graphite, np.clip(crease * (0.20 + anat_boost), 0.0, 0.38) * body_mask)

    # Tasteful crisp collarbone/pec lower plane contour (echoes ref's angular chest planes!)
    pec_line_zone = (
        body_mask
        & (z > 0.035)
        & (nrm_low[..., 2] > 0.35)
        & (y > 0.792)
        & (y < 0.816)
        & (np.abs(x) < 0.092)
    )
    pec_line = smoothstep(0.0032, 0.0008, np.abs(y - (0.805 - 0.06 * np.abs(x)))) * smoothstep(0.010, 0.024, np.abs(x))
    alb = blend_layer(alb, col_graphite, np.where(pec_line_zone, pec_line * 0.26 * (1.0 - spot_clear), 0.0))

    # Very delicate clean wrist contour ring matching the spot.png
    wrist_zone = body_mask & (x > 0.155) & (y > 0.448) & (y < 0.512) & (z > 0.01)
    w_ring = smoothstep(0.0028, 0.0007, np.abs(np.hypot(x - 0.178, y - 0.478) - 0.020))
    alb = blend_layer(alb, col_blue_sketch, np.where(wrist_zone, w_ring * 0.22 * (1.0 - spot_clear), 0.0))

    # Silky matte sketchbook paper PBR params (100% dielectric everywhere!)
    rough = np.full(pos.shape[:-1], 0.88, dtype=np.float32) + (noise_fine - 0.5) * 0.03
    metal = np.zeros(pos.shape[:-1], dtype=np.float32)
    emissive = np.zeros_like(alb)

    # === 3. APPLY ULTRA-MATTE DIELECTRIC VANTABLACK PORTAL SPOTS (#020204, metal=0.0, rough=0.97) ===
    col_void_core = hex_to_rgb("#020204")
    col_void_border = hex_to_rgb("#081126")
    col_fringe_ink = hex_to_rgb("#111520")

    # Crisp anti-aliased dry-ink edge kiss (no blurry grey smudge!)
    alb = blend_layer(alb, col_fringe_ink, fringe_mask * 0.78)

    # Subtle matte abyssal midnight-indigo ink border strictly on outer ~12% rim of hero portals
    swirl = fbm_3d(pos, freq=68.0, octaves=3, seed=199, valid_mask=ink_total > 0.01)
    has_portal = (spot_mask > 0.08) & (core_depth > 0.001)
    outer_ink_rim = smoothstep(0.12, 0.65, spot_mask) * smoothstep(0.30, 0.03, core_depth)
    outer_ink_rim = np.where(has_portal, outer_ink_rim, 0.0).astype(np.float32)

    spot_col = blend_layer(
        np.broadcast_to(col_void_core, pos.shape),
        col_void_border,
        outer_ink_rim * (0.40 + 0.28 * swirl),
    )
    alb = blend_layer(alb, spot_col, ink_total)

    # TRUE bottomless Vantablack void (metallic=0.96, roughness=0.96 -> suppresses 4% dielectric Fresnel lobe F0->~0.0006!)
    spot_rough = np.full(pos.shape[:-1], 0.96, dtype=np.float32)
    spot_metal = 0.96 - 0.14 * outer_ink_rim
    rough = rough * (1.0 - ink_total) + spot_rough * ink_total
    metal = metal * (1.0 - ink_total) + spot_metal * ink_total

    # === 4. CLEAN ABYSSAL FLOATING INK-SPLATTER ORB (comp == 1) ===
    orb_rim_all = np.zeros(pos.shape[:-1], dtype=np.float32)
    if orb_mask.any():
        orb_pts = pos[orb_mask]
        # Exact bbox center measured from NEW baked/the_spot/lowpoly_uv.glb
        orb_ctr = np.array([-0.2616, 1.0166, 0.0241], dtype=np.float32)
        orb_rel = orb_pts - orb_ctr
        dx = orb_rel[:, 0] / 0.094
        dy = orb_rel[:, 1] / 0.093
        dz = orb_rel[:, 2] / 0.034
        r_xy = np.hypot(dx, dy)
        ang_o = np.arctan2(dy, dx)

        # Swirled coordinates so blue-black rim highlight genuinely swirls around the orb!
        sw_ang = ang_o + 2.8 * r_xy + 0.65 * dz
        p_swirl = np.stack(
            [
                orb_ctr[0] + np.cos(sw_ang) * r_xy * 0.085,
                orb_ctr[1] + np.sin(sw_ang) * r_xy * 0.085,
                orb_pts[:, 2] * 1.4,
            ],
            axis=-1,
        )
        o_swirl = fbm_3d(p_swirl, freq=38.0, octaves=4, seed=211)
        o_fine = fbm_3d(orb_pts, freq=115.0, octaves=3, seed=223)

        col_orb_core = hex_to_rgb("#020204")
        col_orb_navy = hex_to_rgb("#07132D")
        col_orb_blue = hex_to_rgb("#132F66")
        col_orb_hi = hex_to_rgb("#26529A")

        # Pure bottomless matte Vantablack core (r_xy < 0.72); crisp swirling blue-black highlight on rim!
        rim_band = smoothstep(0.72, 0.96, r_xy)
        wisps = np.clip((o_swirl - 0.36) * 1.95, 0.0, 1.0) * rim_band
        fine_edge = smoothstep(0.84, 1.02, r_xy) * smoothstep(0.46, 0.80, o_fine)

        orb_c = blend_layer(np.broadcast_to(col_orb_core, orb_pts.shape).copy(), col_orb_navy, rim_band * 0.72)
        orb_c = blend_layer(orb_c, col_orb_blue, wisps * 0.88)
        orb_c = blend_layer(orb_c, col_orb_hi, fine_edge * 0.58)

        alb[orb_mask] = orb_c
        # Velvety matte Vantablack ink orb (rough=0.96 core / 0.90-0.95 rim, metal=0.96 core -> zero glare!)
        rough[orb_mask] = 0.96 - 0.05 * wisps - 0.02 * rim_band
        metal[orb_mask] = 0.96 - 0.28 * rim_band
        # Subtle abyssal swirling blue-black glow (strictly outer rim, matches --emissive-strength 1.0)
        emissive[orb_mask] = (
            col_orb_blue * (0.48 * wisps + 0.08 * rim_band)[:, None]
            + col_orb_hi * (0.34 * fine_edge * o_swirl)[:, None]
        )
        orb_rim_all[orb_mask] = rim_band

    # === 5. SILKY NORMAL MAP (heal nrm_z<0 flips, smooth scan noise, flat voids & cut patches!) ===
    print("[paint] Synthesizing silky smooth tangent normals...")
    nb_vec = decode_normal_map(nrm_high)
    bad_n = (~valid) | (nb_vec[..., 2] < 0.05) | (~np.isfinite(nb_vec).all(axis=-1))
    clean_n_mask = valid & (~bad_n)
    # Clamp steep scan-spike slopes before normalized masked smoothing
    nb_xy_len = np.hypot(nb_vec[..., 0], nb_vec[..., 1])
    spike_atten = np.where(nb_xy_len > 0.35, 0.35 / np.maximum(nb_xy_len, 1e-6), 1.0).astype(np.float32)
    nx_c = smooth_masked(nb_vec[..., 0] * spike_atten, clean_n_mask, sigma=1.9)
    ny_c = smooth_masked(nb_vec[..., 1] * spike_atten, clean_n_mask, sigma=1.9)

    # Gentle clean body relief (0.14), subtle anatomical crease (0.14),
    # near-flat over cleaned tail/bridge patches (0.04), COMPLETELY FLAT inside portals & orb (0.0)!
    keep_baked = np.full(pos.shape[:-1], 0.14, dtype=np.float32)
    keep_baked += np.clip(crease * 0.14, 0.0, 0.14) * body_mask
    keep_baked = keep_baked * (1.0 - clean_patch_w) + 0.04 * clean_patch_w
    keep_baked *= (1.0 - spot_clear * 0.85) * (1.0 - ink_total)
    keep_baked = np.where(orb_mask, 0.0, keep_baked)

    n_clean = np.stack(
        [
            nx_c * keep_baked,
            ny_c * keep_baked,
            np.ones_like(keep_baked),
        ],
        axis=-1,
    )
    n_clean_rgb = encode_normal_map(n_clean)

    # Whisper-delicate cold-press paper texture ONLY on chalk body (zero grain inside portals/orb!)
    paper_grain_h = 0.65 * noise_fine + 0.35 * fbm_3d(pos, freq=260.0, octaves=2, seed=313, valid_mask=body_mask)
    n_paper = height_to_normal(paper_grain_h, valid_mask=body_mask, strength=0.14)
    paper_amt = np.clip((1.0 - ink_total) * (~orb_mask) * (1.0 - spot_clear * 0.5), 0.0, 1.0)
    n_blended = rnm_combine(n_clean_rgb, n_paper, strength=0.45)
    n_final = n_clean_rgb * (1.0 - paper_amt[..., None]) + n_blended * paper_amt[..., None]

    # === 6. CLEAN AO CHANNEL (ao_lift=0.0 so void cores are truly 0.0 while chalk stays bright!) ===
    ao_out = np.where(body_mask, 0.48 + 0.52 * ao_body, 0.0).astype(np.float32)
    void_core_mask = np.clip(
        np.maximum(
            ink_total * (1.0 - outer_ink_rim * 0.4),
            orb_mask.astype(np.float32) * (1.0 - orb_rim_all),
        ),
        0.0,
        1.0,
    )
    ao_out = ao_out * (1.0 - void_core_mask)
    ao_out = np.where(orb_mask & (orb_rim_all > 0.08), np.maximum(ao_out, 0.85), ao_out)

    # Render fast 3D orthographic preview sheet!
    render_mask_preview(pos, nrm_low, valid, alb, CHAR_DIR / "mask_preview.png")

    if args.preview_only:
        return

    print(f"[paint] Saving 2048px PBR maps to {MAPS_DIR}...")
    saved = save_pbr_maps(
        MAPS_DIR,
        albedo_rgb=alb,
        ao=ao_out,
        roughness=rough,
        metallic=metal,
        normal_rgb=n_final,
        valid_mask=valid,
        emissive_rgb=emissive,
        dilate_px=16,
        ao_lift=0.0,
    )
    # Tighten orb emissive UV dilation to 3 px for WebGL mipmap hygiene (#91)
    em_tight = dilate_uv_map(
        np.clip(emissive, 0.0, 1.0), valid, pixels=3, fill_value=(0.0, 0.0, 0.0)
    )
    p_em = MAPS_DIR / "emissive.png"
    Image.fromarray((np.clip(em_tight, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(p_em)
    saved["emissive"] = p_em
    for k, p in saved.items():
        print(f"  saved {k}: {p} ({p.stat().st_size / 1024:.0f} KB)")

    # Verify stats (incl. bad normals fixed and cleaned-patch ink leakage check!)
    leak_tail = int((tail_patch & (ink_total > 0.1)).sum())
    leak_bridge = int((bridge_patch & (ink_total > 0.1)).sum())
    print(
        f"[paint] Stats: comps={n_comps} body={body_mask.sum()} orb={orb_mask.sum()} "
        f"ink_spot_px={(ink_total > 0.5).sum()} ({100.0 * (ink_total > 0.5).sum() / max(body_mask.sum(), 1):.1f}% of body) "
        f"healed_bad_n={(valid & bad_n).sum()} leak_tail={leak_tail} leak_bridge={leak_bridge}"
    )


if __name__ == "__main__":
    main()
