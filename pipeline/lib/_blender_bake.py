"""Headless Blender 4.0.2 Cycles baker: tangent-space normal_high.png + ao.png.

Invoked via ``blender_lock.run_blender`` from ``prep_and_bake.py``.
Arguments after ``--``:
    <high_glb> <low_glb> <out_dir> <res> <ao_samples> <cage_extrusion> <max_ray_distance> <margin>
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import bpy


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_glb(path: str, label: str) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    after = set(bpy.data.objects)
    new_objs = [o for o in (after - before) if o.type == "MESH"]
    if not new_objs:
        raise RuntimeError(f"No mesh objects imported from {label}: {path}")
    # Join if multi-mesh GLB slipped in.
    if len(new_objs) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in new_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = new_objs[0]
        bpy.ops.object.join()
        new_objs = [bpy.context.view_layer.objects.active]
    obj = new_objs[0]
    obj.name = label
    # Ensure world transform is applied identically before bake.
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return new_objs


def _ensure_smooth_highpoly(obj: bpy.types.Object) -> None:
    mesh = obj.data
    n_polys = len(mesh.polygons)
    if n_polys > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * n_polys)
        mesh.update()


def _setup_bake_material(
    obj: bpy.types.Object,
    image: bpy.types.Image,
    mat_name: str,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = image
    tex_node.select = True
    nt.nodes.active = tex_node

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


def _save_non_color_png(image: bpy.types.Image, out_path: Path) -> None:
    import numpy as np

    w, h = image.size[0], image.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(buf)
    rgb = buf.reshape(h, w, 4)[..., :3]
    mean_rgb = rgb.mean(axis=(0, 1))
    print(
        f"[bake] {out_path.name}: size={w}x{h} "
        f"mean={mean_rgb.round(4).tolist()} "
        f"min={rgb.min(axis=(0,1)).round(4).tolist()} "
        f"max={rgb.max(axis=(0,1)).round(4).tolist()}"
    )
    if float(rgb.max()) < 1e-4:
        raise RuntimeError(f"Baked image {out_path.name} is empty/black!")
    image.filepath_raw = str(out_path)
    image.file_format = "PNG"
    image.save()


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        raise RuntimeError("Missing '--' separator for Blender bake arguments")
    args = argv[argv.index("--") + 1 :]
    if len(args) != 8:
        raise RuntimeError(
            "Expected 8 args: high_glb low_glb out_dir res ao_samples cage_extrusion max_ray_distance margin"
        )

    high_glb = args[0]
    low_glb = args[1]
    out_dir = Path(args[2])
    res = int(args[3])
    ao_samples = int(args[4])
    cage_extrusion = float(args[5])
    max_ray_distance = float(args[6])
    margin = int(args[7])

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    _clear_scene()
    high_obj = _import_glb(high_glb, "HighPoly")[0]
    low_obj = _import_glb(low_glb, "LowPoly")[0]

    # Smooth-shade high-poly so Cycles interpolates curved surfaces cleanly;
    # keep low-poly's imported custom split normals intact (matches pos_map/normal_low).
    _ensure_smooth_highpoly(high_obj)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.threads_mode = "AUTO"
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False

    # World settings: white AO background, no distance cutoff except Cycles default.
    world = bpy.data.worlds.new("BakeWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    # Common bake settings.
    bake = scene.render.bake
    bake.use_selected_to_active = True
    bake.use_cage = False
    bake.cage_extrusion = cage_extrusion
    bake.max_ray_distance = max_ray_distance
    bake.margin = margin
    bake.margin_type = "EXTEND"
    bake.use_clear = True
    bake.normal_space = "TANGENT"
    bake.normal_r = "POS_X"
    bake.normal_g = "POS_Y"
    bake.normal_b = "POS_Z"

    # Select high -> active low.
    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    t_import = time.monotonic()
    print(
        f"[bake] Imported high={len(high_obj.data.polygons)} tris, "
        f"low={len(low_obj.data.polygons)} tris in {t_import - t0:.2f}s"
    )

    # --- Bake tangent-space normal_high.png ---
    img_nrm = bpy.data.images.new(
        name="normal_high",
        width=res,
        height=res,
        alpha=False,
        float_buffer=False,
    )
    img_nrm.colorspace_settings.name = "Non-Color"
    # Neutral flat normal background before clear.
    _setup_bake_material(low_obj, img_nrm, "BakeNormalMat")

    scene.cycles.use_adaptive_sampling = False
    scene.cycles.samples = 1
    bpy.ops.object.bake(
        type="NORMAL",
        normal_space="TANGENT",
        use_selected_to_active=True,
        cage_extrusion=cage_extrusion,
        max_ray_distance=max_ray_distance,
        margin=margin,
        margin_type="EXTEND",
        use_clear=True,
    )
    _save_non_color_png(img_nrm, out_dir / "normal_high.png")
    t_nrm = time.monotonic()
    print(f"[bake] normal_high.png baked in {t_nrm - t_import:.2f}s")

    # --- Bake ao.png ---
    img_ao = bpy.data.images.new(
        name="ao",
        width=res,
        height=res,
        alpha=False,
        float_buffer=False,
    )
    img_ao.colorspace_settings.name = "Non-Color"
    _setup_bake_material(low_obj, img_ao, "BakeAOMat")

    scene.cycles.use_adaptive_sampling = ao_samples >= 8
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.adaptive_min_samples = max(6, min(12, ao_samples // 3))
    scene.cycles.samples = ao_samples
    bpy.ops.object.bake(
        type="AO",
        use_selected_to_active=True,
        cage_extrusion=cage_extrusion,
        max_ray_distance=max_ray_distance,
        margin=margin,
        margin_type="EXTEND",
        use_clear=True,
    )
    _save_non_color_png(img_ao, out_dir / "ao.png")
    t_ao = time.monotonic()
    print(f"[bake] ao.png ({ao_samples} spp) baked in {t_ao - t_nrm:.2f}s")
    print(f"[bake] Total Blender bake time: {t_ao - t0:.2f}s")


if __name__ == "__main__":
    main()
