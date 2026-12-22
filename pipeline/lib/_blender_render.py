"""Headless Blender 4.0.2 studio turntable renderer.

Invoked via ``blender_lock.run_blender`` from ``render_turntable.py``.
Arguments after ``--``:
    <glb_path> <out_dir> <samples> <width> <height> [extra_ymin extra_ymax extra_xmin extra_xmax]

Note on coordinate convention:
    glTF Y-up, +Z forward is imported into Blender Z-up, -Y forward:
    (x_b, y_b, z_b) = (x_g, -z_g, y_g).
    Camera azimuth 0° sits at -Y looking toward +Y (front face/chest).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _hex_to_lin_rgba(hex_str: str) -> tuple[float, float, float, float]:
    s = hex_str.lstrip("#")
    r = _srgb_to_linear(int(s[0:2], 16) / 255.0)
    g = _srgb_to_linear(int(s[2:4], 16) / 255.0)
    b = _srgb_to_linear(int(s[4:6], 16) / 255.0)
    return (r, g, b, 1.0)


def _look_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _setup_world(scene: bpy.types.Scene) -> None:
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (620, 0)

    # Flat dark-slate #1B1E26 for camera rays; rich studio gradient for reflections/diffuse.
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (180, 260)

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.location = (180, 60)
    bg_cam.inputs["Color"].default_value = _hex_to_lin_rgba("#1B1E26")
    bg_cam.inputs["Strength"].default_value = 1.0

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-680, -180)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-480, -180)
    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-220, -180)
    elts = ramp.color_ramp.elements
    elts[0].position = 0.0
    elts[0].color = (0.04, 0.045, 0.06, 1.0)
    elts[1].position = 0.48
    elts[1].color = (0.28, 0.30, 0.36, 1.0)
    e2 = ramp.color_ramp.elements.new(0.56)
    e2.color = (0.95, 0.92, 0.88, 1.0)  # bright horizon studio softbox strip
    e3 = ramp.color_ramp.elements.new(0.75)
    e3.color = (0.16, 0.20, 0.28, 1.0)
    e4 = ramp.color_ramp.elements.new(0.95)
    e4.color = (0.72, 0.78, 0.90, 1.0)  # overhead softbox reflection
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])

    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.location = (180, -140)
    bg_env.inputs["Strength"].default_value = 0.75
    nt.links.new(ramp.outputs["Color"], bg_env.inputs["Color"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (420, 0)
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def _add_area_light(
    name: str,
    energy: float,
    color: tuple[float, float, float],
    size_x: float,
    size_y: float,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.shape = "RECTANGLE"
    ldata.energy = energy
    ldata.color = color
    ldata.size = size_x
    ldata.size_y = size_y
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    bpy.context.scene.collection.objects.link(lobj)
    return lobj


def _position_light_rig(
    key: bpy.types.Object,
    fill: bpy.types.Object,
    rim: bpy.types.Object,
    center: Vector,
    height: float,
    azimuth_deg: float,
) -> None:
    """Position 3-point studio lights relative to camera azimuth so every angle reads crisp."""
    r = max(height * 1.9, 1.2)
    base_rad = math.radians(azimuth_deg)

    def _place(lobj: bpy.types.Object, rel_deg: float, elev_factor: float) -> None:
        a = base_rad + math.radians(rel_deg)
        lobj.location = Vector(
            (
                center.x + r * math.sin(a),
                center.y - r * math.cos(a),
                center.z + height * elev_factor,
            )
        )
        _look_at(lobj, center)

    _place(key, 36.0, 0.55)   # warm key light front-right of camera
    _place(fill, -54.0, 0.20)  # cool fill front-left of camera
    _place(rim, 152.0, 0.65)   # crisp rim backlight separating silhouette


def _compute_distance(
    span_w: float,
    span_h: float,
    fov_v_rad: float,
    aspect: float,
    pad: float = 1.18,
) -> float:
    half_vfov = 0.5 * fov_v_rad
    half_hfov = math.atan(math.tan(half_vfov) * aspect)
    dist_h = (0.5 * span_h * pad) / math.tan(half_vfov)
    dist_w = (0.5 * span_w * pad) / math.tan(half_hfov)
    return max(dist_h, dist_w, 0.35)


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        raise RuntimeError("Missing '--' separator for Blender render arguments")
    args = argv[argv.index("--") + 1 :]
    if len(args) not in (5, 9):
        raise RuntimeError(
            "Expected 5 or 9 args: glb_path out_dir samples width height [ymin ymax xmin xmax]"
        )

    glb_path = args[0]
    out_dir = Path(args[1])
    samples = int(args[2])
    width = int(args[3])
    height = int(args[4])
    extra_zoom = [float(x) for x in args[5:9]] if len(args) == 9 else None

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No meshes in {glb_path}")

    # Compute world-space bounding box in Blender coords (Z-up, -Y forward).
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in meshes:
        eval_o = o.evaluated_get(deps)
        for corner in eval_o.bound_box:
            pts.append(eval_o.matrix_world @ Vector(corner))
    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    size = bmax - bmin
    center = 0.5 * (bmin + bmax)
    char_h = max(float(size.z), 0.1)
    char_w = max(float(size.x), float(size.y), 0.1)
    print(
        f"[render] Bounds (Blender Z-up): min={[round(c,3) for c in bmin]} "
        f"max={[round(c,3) for c in bmax]} h={char_h:.3f}"
    )

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.threads_mode = "AUTO"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4

    # Enable OpenImageDenoise if compiled into this Blender build.
    denoiser_items = list(scene.cycles.bl_rna.properties["denoiser"].enum_items.keys())
    if "OPENIMAGEDENOISE" in denoiser_items:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        print("[render] Denoiser: OPENIMAGEDENOISE")
    else:
        scene.cycles.use_denoising = False
        print(f"[render] OIDN unavailable in this build ({denoiser_items}); rendering raw {samples} spp")

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    # Prefer AgX if available in Blender 4.0, with neutral punchy contrast.
    vt_items = list(scene.view_settings.bl_rna.properties["view_transform"].enum_items.keys())
    scene.view_settings.view_transform = "AgX" if "AgX" in vt_items else "Filmic"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    _setup_world(scene)

    # Subtle matte studio floor catching contact shadow without harsh glare.
    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=char_h * 2.5, location=(center.x, center.y, bmin.z))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    fmat = bpy.data.materials.new("FloorMat")
    fmat.use_nodes = True
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    fbsdf.inputs["Base Color"].default_value = _hex_to_lin_rgba("#171A21")
    fbsdf.inputs["Roughness"].default_value = 0.92
    fbsdf.inputs["Specular IOR Level"].default_value = 0.1
    floor.data.materials.append(fmat)

    # Lights scaled to bounding sphere/height squared (inverse-square falloff).
    power_scale = max((char_h * 1.9) ** 2, 0.5)
    key = _add_area_light("KeyLight", 24.0 * power_scale, (1.0, 0.95, 0.89), char_h * 0.95, char_h * 1.15)
    fill = _add_area_light("FillLight", 11.0 * power_scale, (0.76, 0.86, 1.0), char_h * 1.15, char_h * 1.25)
    rim = _add_area_light("RimLight", 28.0 * power_scale, (0.94, 0.97, 1.0), char_h * 0.70, char_h * 1.10)

    # Camera setup (55mm lens -> natural superhero proportions, minimal distortion).
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 55.0
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    fov_v = 2.0 * math.atan(0.5 * cam_data.sensor_height / cam_data.lens)
    aspect = float(width) / float(height)

    full_dist = _compute_distance(char_w, char_h, fov_v, aspect, pad=1.16)
    orbit_views = [
        ("front_0", 0.0),
        ("front_right_35", 35.0),
        ("right_90", 90.0),
        ("back_180", 180.0),
        ("left_270", 270.0),
        ("front_left_325", 325.0),
    ]

    for name, deg in orbit_views:
        rad = math.radians(deg)
        cam_obj.location = Vector(
            (
                center.x + full_dist * math.sin(rad),
                center.y - full_dist * math.cos(rad),
                center.z + char_h * 0.03,
            )
        )
        _look_at(cam_obj, center)
        _position_light_rig(key, fill, rim, center, char_h, deg)
        scene.render.filepath = str(out_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)

    # Hero closeup: Head / Upper Torso (glTF y in [0.58*H, 1.02*H]).
    hero_target = Vector((center.x, center.y, bmin.z + 0.80 * char_h))
    hero_h = 0.44 * char_h
    hero_w = max(char_w * 0.72, hero_h * 0.72)
    hero_dist = _compute_distance(hero_w, hero_h, fov_v, aspect, pad=1.12)
    hero_deg = 12.0
    hrad = math.radians(hero_deg)
    cam_obj.location = Vector(
        (
            hero_target.x + hero_dist * math.sin(hrad),
            hero_target.y - hero_dist * math.cos(hrad),
            hero_target.z + hero_h * 0.05,
        )
    )
    _look_at(cam_obj, hero_target)
    _position_light_rig(key, fill, rim, hero_target, char_h, hero_deg)
    scene.render.filepath = str(out_dir / "hero_closeup.png")
    bpy.ops.render.render(write_still=True)

    # Optional extra zoom (glTF ymin ymax xmin xmax).
    if extra_zoom is not None:
        ymin, ymax, xmin, xmax = extra_zoom
        ez_target = Vector((0.5 * (xmin + xmax), center.y, 0.5 * (ymin + ymax)))
        ez_h = max(ymax - ymin, 0.05)
        ez_w = max(xmax - xmin, 0.05)
        ez_dist = _compute_distance(ez_w, ez_h, fov_v, aspect, pad=1.15)
        ez_deg = 10.0
        erad = math.radians(ez_deg)
        cam_obj.location = Vector(
            (
                ez_target.x + ez_dist * math.sin(erad),
                ez_target.y - ez_dist * math.cos(erad),
                ez_target.z + ez_h * 0.05,
            )
        )
        _look_at(cam_obj, ez_target)
        _position_light_rig(key, fill, rim, ez_target, char_h, ez_deg)
        scene.render.filepath = str(out_dir / "extra_zoom.png")
        bpy.ops.render.render(write_still=True)

    print(f"[render] Rendered all views in {time.monotonic() - t0:.2f}s")


if __name__ == "__main__":
    main()
