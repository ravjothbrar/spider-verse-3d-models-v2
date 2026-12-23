"""Step 1 (Blender): weld UV seams, then decimate -> <cache>/<id>.lo.npz

Usage: blender -b -t 1 --python-exit-code 1 --python decimate_all.py -- <id> [target_tris]
The source models have 1-4k UV islands, so ~40% of their vertices sit on seams and collapsing them smears the texture.
Hence only the shape is decimated here; bake_textures.py unwraps it again and transfers the maps onto the new UVs.
"""
import json, os, struct, sys
import bmesh, bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("VIEWER_CACHE", os.path.join(HERE, ".cache"))
HEAD_SHARE = 0.24         # fraction of the triangles reserved for the head


def read_glb(path):
    d = open(path, "rb").read(); n = struct.unpack_from("<I", d, 12)[0]
    g = json.loads(d[20:20 + n]); b = d[28 + n:]; p = g["meshes"][0]["primitives"][0]

    def acc(i, c):
        a = g["accessors"][i]; dt = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        return np.frombuffer(b, dt, a["count"] * c, g["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, c)
    return acc(p["attributes"]["POSITION"], 3), acc(p["indices"], 1).reshape(-1, 3).astype(np.int32)


def radial(p, c, f):
    d = p - c; r = np.linalg.norm(d, axis=1, keepdims=True); return c + d * f(r) / np.maximum(r, 1e-9)


def head_tris(me, co, head, rad):
    first = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", first)
    v = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", v)
    return int((np.linalg.norm(co[v[first]] - head, axis=1) < rad).sum())


def main(cid, target):
    char = next(c for c in json.load(open(os.path.join(HERE, "characters.json"))) if c["id"] == cid)
    P, F = read_glb(os.path.join(HERE, "..", "models", char["file"]))
    head, rad = np.array(char["head"][:3]), char["head"][3]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new(cid); me.from_pydata(P.tolist(), [], F.tolist()); me.update()
    ob = bpy.data.objects.new(cid, me); bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)

    bm = bmesh.new(); bm.from_mesh(me); n0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    open_edges = sum(len(e.link_faces) != 2 for e in bm.edges)
    print(f"[{cid}] weld {n0} -> {len(bm.verts)} verts, {open_edges} open edges")
    assert not open_edges, "source is not watertight after the weld"
    bm.to_mesh(me); bm.free(); welded = me

    # Faces matter most in close-ups: inflate the head while decimating so its details outweigh the body's, then undo it.
    # The scale is raised until the head holds its share of the triangles.
    src = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", src); src = src.reshape(-1, 3)
    for k in (1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0):
        ob.data = me = welded.copy()
        me.vertices.foreach_set("co", radial(src, head, lambda r: np.where(r < rad, r * k, r + (k - 1) * rad)).astype(np.float32).ravel()); me.update()
        m = ob.modifiers.new("d", "DECIMATE"); m.ratio = target / len(F); m.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier="d"); me = ob.data
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
        co = radial(co.reshape(-1, 3), head, lambda r: np.where(r < rad * k, r / k, r - (k - 1) * rad)).astype(np.float32)
        if head_tris(me, co, head, rad) >= HEAD_SHARE * target: break

    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.object.mode_set(mode="OBJECT")

    nf = len(me.polygons)
    vi = np.empty(nf * 3, np.int32); me.loops.foreach_get("vertex_index", vi)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, cid + ".lo.npz"), P=co, F=vi.reshape(-1, 3))
    print(f"[{cid}] {len(F)} -> {nf} tris, {head_tris(me, co, head, rad)} of them in the head (scale {k})")


a = sys.argv[sys.argv.index("--") + 1:]
main(a[0], int(a[1]) if len(a) > 1 else 12000)
