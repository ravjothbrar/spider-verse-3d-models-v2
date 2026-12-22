"""Headless Blender 4.0.2 GLB packager with full PBR + ORM + Occlusion + Emissive.

Invoked via ``blender_lock.run_blender`` from ``package_glb.py``.
Arguments after ``--``:
    <lowpoly_uv.glb> <maps_dir> <out_glb> <emissive_strength>
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
from io_scene_gltf2.blender.com import gltf2_blender_material_helpers as mh


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_lowpoly(path: str) -> bpy.types.Object:
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {path}")
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
        return bpy.context.view_layer.objects.active
    return meshes[0]


def _load_image(path: Path, colorspace: str) -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def _build_pbr_material(
    maps_dir: Path,
    emissive_strength: float,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name="CharacterPBR")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (600, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Albedo (sRGB) -> Base Color
    albedo_path = maps_dir / "albedo.png"
    if not albedo_path.exists():
        raise FileNotFoundError(f"Missing required map: {albedo_path}")
    tex_albedo = nt.nodes.new("ShaderNodeTexImage")
    tex_albedo.location = (-420, 320)
    tex_albedo.image = _load_image(albedo_path, "sRGB")
    nt.links.new(tex_albedo.outputs["Color"], bsdf.inputs["Base Color"])

    # ORM (Non-Color) -> Separate Color -> R=Occlusion (glTF Output), G=Roughness, B=Metallic
    orm_path = maps_dir / "orm.png"
    if not orm_path.exists():
        raise FileNotFoundError(f"Missing required map: {orm_path}")
    tex_orm = nt.nodes.new("ShaderNodeTexImage")
    tex_orm.location = (-420, 0)
    tex_orm.image = _load_image(orm_path, "Non-Color")

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.mode = "RGB"
    sep.location = (-120, 0)
    nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    # glTF Material Output node group for Occlusion socket export.
    gltf_group_name = mh.get_gltf_node_name()
    if gltf_group_name in bpy.data.node_groups:
        gltf_ng = bpy.data.node_groups[gltf_group_name]
    else:
        gltf_ng = mh.create_settings_group(gltf_group_name)
    gltf_out = nt.nodes.new("ShaderNodeGroup")
    gltf_out.node_tree = gltf_ng
    gltf_out.location = (220, -340)
    nt.links.new(sep.outputs["Red"], gltf_out.inputs["Occlusion"])

    # Normal (Non-Color) -> Normal Map (Tangent Space) -> Normal
    normal_path = maps_dir / "normal.png"
    if not normal_path.exists():
        raise FileNotFoundError(f"Missing required map: {normal_path}")
    tex_norm = nt.nodes.new("ShaderNodeTexImage")
    tex_norm.location = (-420, -300)
    tex_norm.image = _load_image(normal_path, "Non-Color")

    norm_map = nt.nodes.new("ShaderNodeNormalMap")
    norm_map.space = "TANGENT"
    norm_map.inputs["Strength"].default_value = 1.0
    norm_map.location = (-120, -300)
    nt.links.new(tex_norm.outputs["Color"], norm_map.inputs["Color"])
    nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    # Optional Emissive (sRGB) -> Emission Color + Emission Strength
    emissive_path = maps_dir / "emissive.png"
    if emissive_path.exists():
        tex_em = nt.nodes.new("ShaderNodeTexImage")
        tex_em.location = (-420, -580)
        tex_em.image = _load_image(emissive_path, "sRGB")
        nt.links.new(tex_em.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = float(emissive_strength)
        print(f"[package] Attached emissive.png (strength={emissive_strength})")

    return mat


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        raise RuntimeError("Missing '--' separator for Blender package arguments")
    args = argv[argv.index("--") + 1 :]
    if len(args) != 4:
        raise RuntimeError(
            "Expected 4 args: lowpoly_uv.glb maps_dir out_glb emissive_strength"
        )

    low_glb = args[0]
    maps_dir = Path(args[1])
    out_glb = Path(args[2])
    emissive_strength = float(args[3])
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    _clear_scene()
    obj = _import_lowpoly(low_glb)

    # Smooth-shade polygons while keeping imported custom split normals intact.
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    n_polys = len(obj.data.polygons)
    if n_polys > 0:
        obj.data.polygons.foreach_set("use_smooth", [True] * n_polys)
        obj.data.update()

    # Apply PBR material.
    mat = _build_pbr_material(maps_dir, emissive_strength)
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    # Export GLB with normals, tangents, UVs, and packed PBR materials.
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_extras=True,
    )
    print(f"[package] Exported GLB: {out_glb}")


if __name__ == "__main__":
    main()
