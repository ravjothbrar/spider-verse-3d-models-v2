#!/usr/bin/env python3
"""Pack decimated meshes + WebP PBR textures + reference artwork into a single self-contained HTML artifact."""

import base64
import io
import json
import os
import struct
import sys
import numpy as np
from PIL import Image

MODELS_DIR = "/home/antigravity/3d-models-for-spider-game"
REFS_DIR = "/home/antigravity/upload"
CACHE_DIR = "/home/antigravity/spider_pipeline/artifact_viewer/cache"
TEMPLATE_PATH = "/home/antigravity/spider_pipeline/artifact_viewer/viewer_template.html"
OUT_HTML = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b6dee657-41bc-4b9e-a7c8-79c1957517c0/spider_verse_3d_viewer.html"

CHARS = [
    {
        "id": "miles_morales",
        "name": "Miles Morales",
        "file": "miles_morales.glb",
        "ref": "miles_morales_image.png",
        "tris": "84,956",
        "sizeMb": "17.01",
        "note": "Midnight-cobalt honeycomb suit, dripping graffiti spiders, rimmed glowing lenses",
        "closeupTargetY": 0.77,
        "closeupDist": 0.56,
    },
    {
        "id": "spider-gwen",
        "name": "Spider-Gwen",
        "file": "spider-gwen.glb",
        "ref": "spider-gwen.png",
        "tris": "84,978",
        "sizeMb": "14.03",
        "note": "Pearl-white hood, cyan-webbed magenta interior, hex suit & teal high-top sneakers",
        "closeupTargetY": 0.80,
        "closeupDist": 0.55,
    },
    {
        "id": "spiderman_2099",
        "name": "Spider-Man 2099",
        "file": "spiderman_2099.glb",
        "ref": "spiderman 2099.png",
        "tris": "84,973",
        "sizeMb": "10.91",
        "note": "Electric cobalt PCB weave, skull-spider relief lock, ruby blades & silver watch LED",
        "closeupTargetY": 0.73,
        "closeupDist": 0.58,
    },
    {
        "id": "indian_spiderman",
        "name": "Spider-Man India",
        "file": "indian_spiderman.glb",
        "ref": "indian spiderman.png",
        "tris": "84,977",
        "sizeMb": "15.23",
        "badge": "Fixed",
        "note": "Hand-waist overlap & armpit fusion removed (+68 mm X-gap — try Arm Fix + Compare Raw)",
        "closeupTargetY": 0.83,
        "closeupDist": 0.58,
        "waistTargetY": 0.56,
        "waistDist": 1.05,
        "hasRawMesh": True,
    },
    {
        "id": "spiderman_noir",
        "name": "Spider-Man Noir",
        "file": "spiderman_noir.glb",
        "ref": "spider-man noir.png",
        "tris": "84,979",
        "sizeMb": "13.01",
        "note": "Ben-Day halftone wool coat & fedora, satin hatband, leather buckle & glowing goggles",
        "closeupTargetY": 0.82,
        "closeupDist": 0.58,
    },
    {
        "id": "iron_spider",
        "name": "Iron Spider",
        "file": "iron_spider.glb",
        "ref": "iron spider.png",
        "tris": "84,994",
        "sizeMb": "15.05",
        "note": "Anodized crimson & obsidian-navy nanotech armor, 4 champagne-gold pincer legs",
        "closeupTargetY": 0.64,
        "closeupDist": 0.66,
    },
    {
        "id": "doc_ock",
        "name": "Doc Ock",
        "file": "doc_ock.glb",
        "ref": "doc ock.png",
        "tris": "84,996",
        "sizeMb": "16.33",
        "note": "Chrome bellows tentacles, 4 fiery orange claw cores, wool coat & steel waist harness",
        "closeupTargetY": 0.72,
        "closeupDist": 0.68,
    },
    {
        "id": "green_goblin",
        "name": "Green Goblin",
        "file": "green_goblin.glb",
        "ref": "green-goblin.png",
        "tris": "84,985",
        "sizeMb": "16.65",
        "note": "Tattered hood, bronze pumpkin bomb glow, purple hex glider wings & mint nose thruster",
        "closeupTargetY": 0.65,
        "closeupDist": 0.66,
    },
    {
        "id": "the_spot",
        "name": "The Spot",
        "file": "the_spot.glb",
        "ref": "the spot.png",
        "tris": "84,994",
        "sizeMb": "11.43",
        "note": "Sketchbook chalk-white graphite shading, Vantablack void portals & ink-splatter orb",
        "closeupTargetY": 0.80,
        "closeupDist": 0.64,
    },
]


def extract_glb_assets(glb_path):
    """Extract images (mapped by glTF material slot) and emissiveStrength from GLB."""
    with open(glb_path, "rb") as f:
        magic, ver, length = struct.unpack("<4sII", f.read(12))
        clen, ctype = struct.unpack("<I4s", f.read(8))
        gltf = json.loads(f.read(clen))
        blen, btype = struct.unpack("<I4s", f.read(8))
        bin_data = f.read(blen)

    mat = gltf["materials"][0]
    pbr = mat.get("pbrMetallicRoughness", {})
    ext = mat.get("extensions", {})
    emissive_strength = float(
        ext.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)
    )

    def read_tex_img(tex_info):
        if not tex_info:
            return None
        tex = gltf["textures"][tex_info["index"]]
        img_def = gltf["images"][tex["source"]]
        bv = gltf["bufferViews"][img_def["bufferView"]]
        offset = bv.get("byteOffset", 0)
        raw = bin_data[offset : offset + bv["byteLength"]]
        return Image.open(io.BytesIO(raw)).convert("RGB")

    return {
        "albedo": read_tex_img(pbr.get("baseColorTexture")),
        "orm": read_tex_img(pbr.get("metallicRoughnessTexture")),
        "normal": read_tex_img(mat.get("normalTexture")),
        "emissive": read_tex_img(mat.get("emissiveTexture")),
        "emissiveStrength": round(emissive_strength, 3),
    }


def img_to_webp_b64(img, size=None, max_h=None, quality=80):
    im = img.copy()
    if size is not None:
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    elif max_h is not None and im.height > max_h:
        new_w = max(1, int(round(im.width * (max_h / im.height))))
        im = im.resize((new_w, max_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality, method=6)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def is_all_black(img, thresh=4):
    if img is None:
        return True
    arr = np.asarray(img, dtype=np.uint8)
    return int(arr.max()) <= thresh


def build_payload(albedo_size, albedo_q, aux_size, norm_q, orm_q, ref_max_h, ref_q):
    packed_chars = []
    sizes = []
    for c in CHARS:
        glb_path = os.path.join(MODELS_DIR, c["file"])
        mesh_path = os.path.join(CACHE_DIR, f"{c['id']}.mesh.gz")
        ref_path = os.path.join(REFS_DIR, c["ref"])

        with open(mesh_path, "rb") as f:
            mesh_gz = f.read()
        mesh_b64 = base64.b64encode(mesh_gz).decode("ascii")

        assets = extract_glb_assets(glb_path)
        albedo_b64 = img_to_webp_b64(assets["albedo"], size=albedo_size, quality=albedo_q)
        normal_b64 = img_to_webp_b64(assets["normal"], size=aux_size, quality=norm_q)
        orm_b64 = img_to_webp_b64(assets["orm"], size=aux_size, quality=orm_q)
        emissive_b64 = ""
        if not is_all_black(assets["emissive"]):
            emissive_b64 = img_to_webp_b64(assets["emissive"], size=aux_size, quality=orm_q)

        ref_img = Image.open(ref_path)
        # Preserve transparency over a clean dark-neutral matte for crisp thumbnails
        if ref_img.mode in ("RGBA", "LA", "P"):
            ref_rgba = ref_img.convert("RGBA")
            bg = Image.new("RGBA", ref_rgba.size, (26, 29, 36, 255))
            bg.alpha_composite(ref_rgba)
            ref_rgb = bg.convert("RGB")
        else:
            ref_rgb = ref_img.convert("RGB")
        ref_b64 = img_to_webp_b64(ref_rgb, max_h=ref_max_h, quality=ref_q)

        entry = {
            "id": c["id"],
            "name": c["name"],
            "file": c["file"],
            "tris": c["tris"],
            "sizeMb": c["sizeMb"],
            "note": c["note"],
            "emissiveStrength": assets["emissiveStrength"],
            "closeupTargetY": c["closeupTargetY"],
            "closeupDist": c["closeupDist"],
            "mesh": mesh_b64,
            "albedo": albedo_b64,
            "normal": normal_b64,
            "orm": orm_b64,
            "emissive": emissive_b64,
            "ref": ref_b64,
        }
        if "badge" in c:
            entry["badge"] = c["badge"]
        if "waistTargetY" in c:
            entry["waistTargetY"] = c["waistTargetY"]
            entry["waistDist"] = c["waistDist"]
        if c.get("hasRawMesh"):
            raw_path = os.path.join(CACHE_DIR, f"{c['id']}_raw.mesh.gz")
            with open(raw_path, "rb") as f:
                entry["rawMesh"] = base64.b64encode(f.read()).decode("ascii")

        total_chars = sum(len(entry.get(k, "")) for k in ("mesh", "albedo", "normal", "orm", "emissive", "ref", "rawMesh"))
        sizes.append((c["id"], total_chars, len(mesh_b64), len(albedo_b64), len(normal_b64), len(orm_b64), len(emissive_b64), len(ref_b64), assets["emissiveStrength"]))
        packed_chars.append(entry)

    return packed_chars, sizes


def main():
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        template = f.read()

    if "/*__SPIDER_DATA__*/" not in template:
        raise RuntimeError("Placeholder /*__SPIDER_DATA__*/ missing from viewer_template.html")

    # Step down texture size/quality automatically if payload exceeds 3.8 MB
    profiles = [
        (1024, 80, 512, 88, 80, 360, 80),
        (1024, 72, 512, 82, 74, 340, 76),
        (768, 78, 512, 84, 76, 320, 76),
        (768, 70, 512, 80, 70, 300, 74),
        (512, 82, 384, 84, 76, 300, 74),
    ]

    chosen_html = None
    chosen_sizes = None
    chosen_profile = None

    for prof in profiles:
        packed, sizes = build_payload(*prof)
        data_json = json.dumps(packed, separators=(",", ":"))
        html = template.replace("/*__SPIDER_DATA__*/", data_json, 1)
        mb = len(html.encode("utf-8")) / (1024 * 1024)
        print(f"Profile {prof} -> total HTML = {mb:.2f} MB")
        chosen_html = html
        chosen_sizes = sizes
        chosen_profile = prof
        if mb <= 4.2:
            break

    # Omit trailing </html> so write_to_file registers ArtifactMetadata cleanly
    stripped = chosen_html.rstrip()
    if stripped.endswith("</html>"):
        stripped = stripped[: -len("</html>")].rstrip()

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(stripped + "\n")

    print(f"\nChosen profile: {chosen_profile}")
    print(f"Wrote {OUT_HTML} ({len(stripped.encode('utf-8')) / (1024*1024):.2f} MB, without closing </html>)")
    print("\nPer-character base64 KB breakdown:")
    print(f"{'id':18s} {'total':>7s} {'mesh':>6s} {'albedo':>7s} {'norm':>6s} {'orm':>6s} {'emis':>6s} {'ref':>5s} {'eStr':>5s}")
    for cid, tot, m, a, n, o, e, r, estr in chosen_sizes:
        print(f"{cid:18s} {tot/1024:7.1f} {m/1024:6.1f} {a/1024:7.1f} {n/1024:6.1f} {o/1024:6.1f} {e/1024:6.1f} {r/1024:5.1f} {estr:5.2f}")


if __name__ == "__main__":
    main()
