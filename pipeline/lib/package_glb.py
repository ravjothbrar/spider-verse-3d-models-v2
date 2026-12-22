#!/usr/bin/env python3
"""Package lowpoly_uv.glb and PBR PNG maps into a validated glTF 2.0 binary (.glb).

Usage:
    python package_glb.py <lowpoly_uv.glb> <maps_dir> <out_glb> [--emissive-strength 1.5]
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

from blender_lock import run_blender


def _read_glb_chunks(glb_path: Path) -> tuple[dict, bytes]:
    data = glb_path.read_bytes()
    if len(data) < 12:
        raise ValueError(f"GLB too short: {glb_path}")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Invalid GLB header magic={magic:#x} version={version}")
    if length != len(data):
        raise ValueError(f"GLB length mismatch header={length} actual={len(data)}")

    offset = 12
    gltf_json = None
    bin_chunk = b""
    while offset < length:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        payload = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            gltf_json = json.loads(payload.decode("utf-8"))
        elif chunk_type == 0x004E4942:  # BIN
            bin_chunk = payload

    if gltf_json is None:
        raise ValueError(f"GLB missing JSON chunk: {glb_path}")
    return gltf_json, bin_chunk


def _read_accessor(gltf: dict, bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    comp_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    ncomp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dtype = comp_map[acc["componentType"]]
    ncomp = ncomp_map[acc["type"]]
    count = acc["count"]
    stride = bv.get("byteStride")
    item_size = np.dtype(dtype).itemsize * ncomp
    if stride and stride != item_size:
        raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=count * stride, offset=offset)
        raw = raw.reshape(count, stride)[:, :item_size].copy()
        return raw.view(dtype).reshape(count, ncomp)
    arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * ncomp, offset=offset)
    return arr.reshape(count, ncomp) if ncomp > 1 else arr


def validate_glb(glb_path: Path, expect_emissive: bool = False) -> dict:
    """Validate geometry attributes, PBR textures, bounds, and NaN cleanliness."""
    gltf, bin_chunk = _read_glb_chunks(glb_path)
    errors: list[str] = []

    meshes = gltf.get("meshes", [])
    if not meshes or not meshes[0].get("primitives"):
        raise ValueError(f"No mesh primitives in {glb_path}")
    prim = meshes[0]["primitives"][0]
    attrs = prim.get("attributes", {})

    for req_attr in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"):
        if req_attr not in attrs:
            errors.append(f"Missing vertex attribute: {req_attr}")
        else:
            arr = _read_accessor(gltf, bin_chunk, attrs[req_attr])
            if not np.isfinite(arr).all():
                errors.append(f"Non-finite values in attribute {req_attr}")

    pos = _read_accessor(gltf, bin_chunk, attrs["POSITION"])
    min_pt = pos.min(axis=0)
    max_pt = pos.max(axis=0)
    min_y = float(min_pt[1])
    if abs(min_y) > 0.01:
        errors.append(f"min_y={min_y:.5f} outside ±0.01 of ground plane 0.0")

    idx_arr = _read_accessor(gltf, bin_chunk, prim["indices"])
    tri_count = int(idx_arr.shape[0] // 3)
    vert_count = int(pos.shape[0])

    mats = gltf.get("materials", [])
    if not mats:
        errors.append("No materials present in GLB")
        tex_report = {}
    else:
        mat = mats[0]
        pbr = mat.get("pbrMetallicRoughness", {})
        tex_report = {
            "baseColorTexture": pbr.get("baseColorTexture", {}).get("index"),
            "metallicRoughnessTexture": pbr.get("metallicRoughnessTexture", {}).get("index"),
            "occlusionTexture": mat.get("occlusionTexture", {}).get("index"),
            "normalTexture": mat.get("normalTexture", {}).get("index"),
            "emissiveTexture": mat.get("emissiveTexture", {}).get("index"),
            "emissiveFactor": mat.get("emissiveFactor"),
            "emissiveStrength": mat.get("extensions", {})
            .get("KHR_materials_emissive_strength", {})
            .get("emissiveStrength"),
        }
        for req_tex in ("baseColorTexture", "metallicRoughnessTexture", "occlusionTexture", "normalTexture"):
            if tex_report[req_tex] is None:
                errors.append(f"Missing required material texture: {req_tex}")
        if expect_emissive and tex_report["emissiveTexture"] is None:
            errors.append("Expected emissiveTexture (emissive.png present) but missing in GLB")

    size_mb = glb_path.stat().st_size / (1024.0 * 1024.0)
    report = {
        "path": str(glb_path),
        "size_mb": round(size_mb, 2),
        "verts": vert_count,
        "tris": tri_count,
        "bounds_min": [round(float(x), 4) for x in min_pt],
        "bounds_max": [round(float(x), 4) for x in max_pt],
        "attributes": sorted(attrs.keys()),
        "textures": tex_report,
        "num_images": len(gltf.get("images", [])),
        "extensionsUsed": gltf.get("extensionsUsed", []),
        "errors": errors,
    }
    print(f"[validate] {json.dumps(report, indent=2)}")
    if errors:
        raise RuntimeError(f"GLB validation failed for {glb_path}: {errors}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lowpoly_uv_glb", type=Path)
    parser.add_argument("maps_dir", type=Path)
    parser.add_argument("out_glb", type=Path)
    parser.add_argument("--emissive-strength", type=float, default=1.5)
    args = parser.parse_args()

    low_glb = args.lowpoly_uv_glb.resolve()
    maps_dir = args.maps_dir.resolve()
    out_glb = args.out_glb.resolve()

    blender_script = LIB_DIR / "_blender_package.py"
    run_blender(
        blender_script,
        [low_glb, maps_dir, out_glb, args.emissive_strength],
        threads=2,
        check=True,
    )

    expect_emissive = (maps_dir / "emissive.png").exists()
    validate_glb(out_glb, expect_emissive=expect_emissive)


if __name__ == "__main__":
    main()
