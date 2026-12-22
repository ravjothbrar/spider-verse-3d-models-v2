#!/usr/bin/env python3
"""Decimate all 9 final Spider-Verse GLBs (+ raw Indian Spider-Man) into compact watertight gzipped binary meshes for the self-contained WebGL2 artifact viewer."""

import gzip
import json
import os
import struct
import bmesh
import bpy
import numpy as np

MODELS_DIR = "/home/antigravity/3d-models-for-spider-game"
ORIGINALS_DIR = "/home/antigravity/spider_pipeline/originals"
CACHE_DIR = "/home/antigravity/spider_pipeline/artifact_viewer/cache"

TARGETS = [
    ("miles_morales", f"{MODELS_DIR}/miles_morales.glb", 13000, False),
    ("spider-gwen", f"{MODELS_DIR}/spider-gwen.glb", 13000, False),
    ("spiderman_2099", f"{MODELS_DIR}/spiderman_2099.glb", 13000, False),
    ("indian_spiderman", f"{MODELS_DIR}/indian_spiderman.glb", 13000, False),
    ("spiderman_noir", f"{MODELS_DIR}/spiderman_noir.glb", 13000, False),
    ("iron_spider", f"{MODELS_DIR}/iron_spider.glb", 13000, False),
    ("doc_ock", f"{MODELS_DIR}/doc_ock.glb", 13000, False),
    ("green_goblin", f"{MODELS_DIR}/green_goblin.glb", 13000, False),
    ("the_spot", f"{MODELS_DIR}/the_spot.glb", 13000, False),
    ("indian_spiderman_raw", f"{ORIGINALS_DIR}/indian_spiderman.glb", 12000, True),
]


def read_glb_bbox(path):
    with open(path, "rb") as f:
        magic, ver, length = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise ValueError(f"Not a GLB: {path}")
        clen, ctype = struct.unpack("<I4s", f.read(8))
        gltf = json.loads(f.read(clen))
    mins, maxs = [], []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            acc_idx = prim["attributes"].get("POSITION")
            if acc_idx is not None:
                acc = gltf["accessors"][acc_idx]
                if "min" in acc and "max" in acc:
                    mins.append(acc["min"])
                    maxs.append(acc["max"])
    if not mins:
        return None, None
    bmin = np.min(np.array(mins, dtype=np.float64), axis=0)
    bmax = np.max(np.array(maxs, dtype=np.float64), axis=0)
    return bmin, bmax


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_and_weld(glb_path, is_raw):
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=glb_path)
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"No mesh objects in {glb_path}")

    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    mesh = obj.data
    # Weld duplicate UV-seam vertices so DECIMATE sees a watertight mesh (UVs live on loops and stay intact!)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    n_pre_weld = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    n_post_weld = len(bm.verts)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    if not is_raw and not (n_post_weld < n_pre_weld * 0.90):
        raise RuntimeError(
            f"Expected UV-seam weld to drop vertex count significantly, got {n_pre_weld} -> {n_post_weld}"
        )
    return obj, n_pre_weld, n_post_weld


def apply_decimate(obj, cur_target, delimit_uv):
    mesh = obj.data
    mesh.calc_loop_triangles()
    src_tris = len(mesh.loop_triangles)
    ratio = min(1.0, float(cur_target) / max(1, src_tris))
    if ratio < 0.999:
        mod = obj.modifiers.new(name="Decimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        mod.delimit = {"UV"} if delimit_uv else set()
        bpy.ops.object.modifier_apply(modifier=mod.name)
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    mesh.calc_loop_triangles()
    return src_tris, len(mesh.loop_triangles)


def extract_and_pack(char_id, glb_path, target_tris, is_raw):
    orig_min, orig_max = read_glb_bbox(glb_path)
    cur_target = target_tris

    for attempt in range(5):
        used_delimit = not is_raw
        obj, n_pre_weld, n_post_weld = import_and_weld(glb_path, is_raw)
        src_tris, n_tris = apply_decimate(obj, cur_target, delimit_uv=used_delimit)

        if used_delimit and n_tris > cur_target * 1.4:
            print(f"[{char_id}] delimit={{'UV'}} stopped at {n_tris} tris (>1.4x {cur_target}); retrying without delimit")
            used_delimit = False
            obj, n_pre_weld, n_post_weld = import_and_weld(glb_path, is_raw)
            src_tris, n_tris = apply_decimate(obj, cur_target, delimit_uv=False)

        mesh = obj.data
        n_loops = n_tris * 3

        tri_verts = np.empty(n_loops, dtype=np.int32)
        tri_loops = np.empty(n_loops, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri_verts)
        mesh.loop_triangles.foreach_get("loops", tri_loops)

        n_v = len(mesh.vertices)
        verts_co = np.empty(n_v * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", verts_co)
        verts_co = verts_co.reshape((n_v, 3))
        pos_b = verts_co[tri_verts]

        # Smooth vertex normals (normal maps carry sharp surface detail)
        verts_n = np.empty(n_v * 3, dtype=np.float32)
        mesh.vertices.foreach_get("normal", verts_n)
        verts_n = verts_n.reshape((n_v, 3))
        norm_b = verts_n[tri_verts]

        # Convert Blender Z-up (bx, by, bz) -> glTF Y-up (bx, bz, -by)
        pos_g = np.empty_like(pos_b)
        pos_g[:, 0] = pos_b[:, 0]
        pos_g[:, 1] = pos_b[:, 2]
        pos_g[:, 2] = -pos_b[:, 1]

        norm_g = np.empty_like(norm_b)
        norm_g[:, 0] = norm_b[:, 0]
        norm_g[:, 1] = norm_b[:, 2]
        norm_g[:, 2] = -norm_b[:, 1]
        nlen = np.linalg.norm(norm_g, axis=1, keepdims=True)
        nlen = np.where(nlen < 1e-8, 1.0, nlen)
        norm_g = norm_g / nlen

        if not is_raw and len(mesh.uv_layers) > 0:
            uv_data = np.empty(len(mesh.loops) * 2, dtype=np.float32)
            mesh.uv_layers[0].data.foreach_get("uv", uv_data)
            uv_data = uv_data.reshape((len(mesh.loops), 2))
            uv_g = uv_data[tri_loops].copy()
            uv_g[:, 1] = 1.0 - uv_g[:, 1]
        else:
            uv_g = np.zeros((n_loops, 2), dtype=np.float32)

        bmin = pos_g.min(axis=0).astype(np.float32)
        bmax = pos_g.max(axis=0).astype(np.float32)
        prange = np.maximum(bmax - bmin, 1e-6)

        if is_raw:
            uv_min = np.array([0.0, 0.0], dtype=np.float32)
            uv_max = np.array([1.0, 1.0], dtype=np.float32)
        else:
            uv_min = uv_g.min(axis=0).astype(np.float32)
            uv_max = uv_g.max(axis=0).astype(np.float32)
        urange = np.maximum(uv_max - uv_min, 1e-6)

        # Quantize pos/uv to 12-bit shifted into uint16 for tight gzip compression
        pos_q = (np.clip(np.round((pos_g - bmin) / prange * 4095.0), 0, 4095).astype(np.uint16) << 4)
        norm_q = np.clip(np.round(norm_g * 127.0), -127, 127).astype(np.int8)
        if is_raw:
            uv_q = np.zeros((n_loops, 2), dtype=np.uint16)
        else:
            uv_q = (np.clip(np.round((uv_g - uv_min) / urange * 4095.0), 0, 4095).astype(np.uint16) << 4)

        key_arr = np.empty((n_loops, 13), dtype=np.uint8)
        key_arr[:, 0:6] = pos_q.view(np.uint8).reshape((n_loops, 6))
        key_arr[:, 6:9] = norm_q.view(np.uint8).reshape((n_loops, 3))
        key_arr[:, 9:13] = uv_q.view(np.uint8).reshape((n_loops, 4))
        key_bytes = np.ascontiguousarray(key_arr).view(np.dtype((np.void, 13))).ravel()

        _, first_idx, inv_idx = np.unique(key_bytes, return_index=True, return_inverse=True)
        n_unique = len(first_idx)
        if n_unique > 65000:
            print(f"[{char_id}] attempt {attempt+1}: {n_unique} verts > 65000, reducing target...")
            cur_target = int(cur_target * 0.78)
            continue

        max_bbox_err = 0.0
        if orig_min is not None and orig_max is not None:
            err_min = np.max(np.abs(bmin - orig_min))
            err_max = np.max(np.abs(bmax - orig_max))
            max_bbox_err = float(max(err_min, err_max))
            if max_bbox_err > 0.02:
                raise RuntimeError(
                    f"[{char_id}] BBOX MISMATCH! max_err={max_bbox_err:.4f}\n"
                    f"  orig_min={orig_min} orig_max={orig_max}\n"
                    f"  conv_min={bmin} conv_max={bmax}"
                )

        order = np.argsort(first_idx)
        remap = np.empty(n_unique, dtype=np.int32)
        remap[order] = np.arange(n_unique, dtype=np.int32)
        unique_loop_idx = first_idx[order]

        out_pos = pos_q[unique_loop_idx]
        out_norm = norm_q[unique_loop_idx]
        out_uv = uv_q[unique_loop_idx]
        out_idx = remap[inv_idx].astype(np.uint16)

        # Verify watertightness (unique 3D positions) and UV stretching
        upos_bytes = np.ascontiguousarray(out_pos).view(np.dtype((np.void, 6))).ravel()
        unique_3d_pos = len(np.unique(upos_bytes))
        if unique_3d_pos > n_tris * 0.65:
            raise RuntimeError(
                f"[{char_id}] NON-WATERTIGHT MESH! unique_3d_pos={unique_3d_pos} > 0.65 * tris ({n_tris})"
            )

        stretched_uv_tris = 0
        if not is_raw:
            tri_idx = out_idx.reshape(-1, 3)
            u_f = out_uv.astype(np.float32) / 65535.0
            du01 = np.linalg.norm(u_f[tri_idx[:, 1]] - u_f[tri_idx[:, 0]], axis=1)
            du12 = np.linalg.norm(u_f[tri_idx[:, 2]] - u_f[tri_idx[:, 1]], axis=1)
            du20 = np.linalg.norm(u_f[tri_idx[:, 0]] - u_f[tri_idx[:, 2]], axis=1)
            stretched_uv_tris = int(np.sum((du01 > 0.25) | (du12 > 0.25) | (du20 > 0.25)))

        header = struct.pack(
            "<II3f3f2f2f",
            n_unique,
            len(out_idx),
            float(bmin[0]), float(bmin[1]), float(bmin[2]),
            float(bmax[0]), float(bmax[1]), float(bmax[2]),
            float(uv_min[0]), float(uv_min[1]),
            float(uv_max[0]), float(uv_max[1]),
        )
        assert len(header) == 48
        raw_bin = header + out_pos.tobytes() + out_norm.tobytes() + out_uv.tobytes() + out_idx.tobytes()
        gz_bytes = gzip.compress(raw_bin, compresslevel=9)

        out_path = os.path.join(CACHE_DIR, f"{char_id}.mesh.gz")
        with open(out_path, "wb") as f:
            f.write(gz_bytes)

        print(
            f"[OK] {char_id:20s} | weld:{n_pre_weld:6d}->{n_post_weld:5d} | "
            f"tris={n_tris:5d} | u3d={unique_3d_pos:5d} | verts={n_unique:5d} | "
            f"strUV={stretched_uv_tris:3d} | delim={int(used_delimit)} | "
            f"gz={len(gz_bytes)/1024:5.1f} KB | bbox_err={max_bbox_err:.5f}"
        )
        return

    raise RuntimeError(f"[{char_id}] Could not fit under 65000 vertices after 5 attempts")


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    total_gz = 0
    for char_id, path, tris, is_raw in TARGETS:
        extract_and_pack(char_id, path, tris, is_raw)
        total_gz += os.path.getsize(os.path.join(CACHE_DIR, f"{char_id}.mesh.gz"))
    print(f"ALL DONE: total gzipped meshes = {total_gz / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
