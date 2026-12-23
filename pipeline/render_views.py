"""Fast flexible multi-view renderer: contact sheet of camera shots of one GLB (CPU Cycles, no denoiser).
blender -b -P render_views.py -- in.glb out.png [--res 700] [--spp 24] [--clay] [--threads N] SHOT...
SHOT = az,yc,h[,xc[,elev[,zc]]]  azimuth deg (0=front,+Z; 90=viewed from +X), look-at height, vertical extent (metres), x centre, elevation deg, z centre
Views tile left to right, 4 per row. --clay drops albedo (keeps normal map); --bare drops the normal map too."""
import bpy, sys, math, os, tempfile, argparse
import numpy as np
from mathutils import Vector
ap = argparse.ArgumentParser()
ap.add_argument("glb"); ap.add_argument("out"); ap.add_argument("shots", nargs="*")
ap.add_argument("--res", type=int, default=700); ap.add_argument("--aspect", type=float, default=.8)
ap.add_argument("--spp", type=int, default=10); ap.add_argument("--clay", action="store_true"); ap.add_argument("--bare", action="store_true")
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--cols", type=int, default=4)
ap.add_argument("--bg", default="0.05,0.055,0.07")
# shots may start with '-' (negative azimuth): use = 325 instead
a = ap.parse_intermixed_args(sys.argv[sys.argv.index("--") + 1:])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.abspath(a.glb))
ms = [o for o in bpy.data.objects if o.type == "MESH"]
pts = [o.matrix_world @ Vector(c) for o in ms for c in o.bound_box]
H = max(p.z for p in pts); zc = 0
if not a.shots: a.shots = [f"{d},{H/2},{H*1.08}" for d in (0, 35, 90, 135, 180, 225, 270, 325)]
if a.clay or a.bare:
    for m in bpy.data.materials:
        if not m.use_nodes: continue
        nt = m.node_tree
        for n in nt.nodes:
            if n.type == "BSDF_PRINCIPLED":
                for k, v in (("Base Color", (.6, .6, .6, 1)), ("Metallic", 0), ("Roughness", .45), ("Emission Strength", 0)):
                    for l in list(n.inputs[k].links): nt.links.remove(l)
                    n.inputs[k].default_value = v
                if a.bare:
                    for l in list(n.inputs["Normal"].links): nt.links.remove(l)
s = bpy.context.scene; s.render.engine = "CYCLES"; c = s.cycles
c.samples = a.spp; c.use_denoising = False; c.max_bounces = 3; c.sample_clamp_indirect = 2; c.adaptive_threshold = .03; c.use_adaptive_sampling = True
s.render.threads_mode = "FIXED"; s.render.threads = a.threads; s.render.use_persistent_data = True
s.render.resolution_y = a.res; s.render.resolution_x = int(a.res * a.aspect)
s.view_settings.view_transform = "Standard"
w = s.world = bpy.data.worlds.new("w"); w.use_nodes = True; nt = w.node_tree; bgn = nt.nodes["Background"]
# soft vertical gradient environment; dark for camera rays
geo = nt.nodes.new("ShaderNodeTexCoord"); sep = nt.nodes.new("ShaderNodeSeparateXYZ"); ramp = nt.nodes.new("ShaderNodeValToRGB")
mp = nt.nodes.new("ShaderNodeMapRange"); mp.inputs[1].default_value = -1
nt.links.new(geo.outputs["Generated"], sep.inputs[0]); nt.links.new(sep.outputs[2], mp.inputs[0]); nt.links.new(mp.outputs[0], ramp.inputs[0])
ramp.color_ramp.elements[0].color = (.18, .18, .22, 1); ramp.color_ramp.elements[1].color = (.75, .8, .9, 1)
nt.links.new(ramp.outputs[0], bgn.inputs[0]); bgn.inputs[1].default_value = .55
lp = nt.nodes.new("ShaderNodeLightPath"); b2 = nt.nodes.new("ShaderNodeBackground"); b2.inputs[0].default_value = (*map(float, a.bg.split(",")), 1)
mx = nt.nodes.new("ShaderNodeMixShader"); nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0]); nt.links.new(bgn.outputs[0], mx.inputs[1]); nt.links.new(b2.outputs[0], mx.inputs[2])
nt.links.new(mx.outputs[0], nt.nodes["World Output"].inputs[0])
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); s.collection.objects.link(cam); s.camera = cam
cam.data.sensor_fit = "VERTICAL"; cam.data.angle = math.radians(20); cam.data.clip_start = .01
def light(e, sz, col):
    l = bpy.data.lights.new("l", "AREA"); l.energy = e; l.size = sz; l.color = col
    o = bpy.data.objects.new("l", l); s.collection.objects.link(o); return o
L = [(light(38, 1.0, (1, .96, .9)), 38, 40), (light(12, 1.4, (.8, .88, 1)), -55, 15), (light(36, .8, (1, 1, 1)), 155, 45)]
def place(o, t, az, el, d):
    A, E = math.radians(az), math.radians(el)
    o.location = t + d * Vector((math.sin(A) * math.cos(E), -math.cos(A) * math.cos(E), math.sin(E)))
    o.rotation_euler = (t - o.location).to_track_quat("-Z", "Y").to_euler()
tiles = []; tmp = tempfile.mkdtemp()
for i, sh in enumerate(a.shots):
    v = [float(x) for x in sh.split(",")] + [0] * 6
    az, yc, h, xc, el, z = v[:6]
    t = Vector((xc, -z, yc)); place(cam, t, az, el, h / 2 / math.tan(math.radians(10)))
    mid = Vector((0, 0, H / 2))
    for o, da, e in L: place(o, mid, az + da, e, 2.2)
    f = f"{tmp}/{i}.png"; s.render.filepath = f; bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(f); W_, H_ = im.size; px = np.empty(W_ * H_ * 4, np.float32); im.pixels.foreach_get(px); tiles.append(px.reshape(H_, W_, 4)[::-1])
C = min(a.cols, len(tiles)); R = -(-len(tiles) // C)
sheet = np.zeros((R * tiles[0].shape[0], C * tiles[0].shape[1], 4), np.float32); sheet[..., 3] = 1
for i, t in enumerate(tiles):
    r, q = divmod(i, C); sheet[r * t.shape[0]:(r + 1) * t.shape[0], q * t.shape[1]:(q + 1) * t.shape[1]] = t
o = bpy.data.images.new("s", sheet.shape[1], sheet.shape[0]); o.pixels.foreach_set(sheet[::-1].ravel())
out = os.path.abspath(a.out); o.filepath_raw = out + ".part"; o.file_format = "PNG"; o.save(); os.replace(out + ".part", out)  # never leave a truncated sheet
