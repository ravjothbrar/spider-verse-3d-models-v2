# Handoff prompt for Claude Code (paste this as the first message)

> **Completed 2026-12-24.** All nine characters are finished and approved by the owner. This file is kept for history; see README.md.


You are continuing a 3D-model quality overhaul. Repo: https://github.com/ravjothbrar/spider-verse-3d-models-v2 (clone it, work on a branch, push to it; I own it).

## Project
9 Spider-Verse character GLBs, originally untextured, from https://github.com/ravjothbrar/3d-models-for-spider-game. Goal: textured PBR models (real 3D-ness: normal/roughness/metal maps), smooth, sharp, solid (no holes), and visually close to the reference images in `reference/` (doc ock, green-goblin, indian spiderman, iron spider, miles_morales, spider-gwen, spider-man noir, spiderman 2099, the spot).

## Repo layout
- `models/*.glb`: current V2 models (~85k tris each, ~7-13 MB, watertight).
- `reference/*.png`: reference image per character.
- `pipeline/`: scripts from the previous VM. `lib/` (prep_and_bake.py, paint_utils.py, _blender_bake.py), `chars/<char>/paint.py` (per-character procedural painting), viewer build scripts (`decimate_all.py`, `pack_artifact.py`, `viewer_template.html`). NOT included: the intermediate `baked/` meshes, `fixed_originals/`, caches and texture maps. If a script needs a missing input, regenerate it from `models/*.glb` (re-bake/re-texture) instead of searching for it.
- `viewer/index.html`: standalone WebGL2 PBR viewer, OLD V1-era build (13k-tri decimated, 512px albedo). Needs rebuilding from the V2 GLBs.

## Status
Approved (two strict reviewers, >=9.5/10): iron_spider (solid symmetrical eyes), the_spot, spiderman_noir, doc_ock (face overhaul), green_goblin (face overhaul), miles_morales.
NOT yet reviewed/approved: spider-gwen, indian_spiderman, spiderman_2099 (GLBs are included but unverified).

## Full user requirements (do not drop any)
1. Doc Ock and Green Goblin faces needed lots of work (done; re-check only if regressions).
2. The Spot: the tail and two floating pieces behind him are removed; model must have exactly 2 components (body + orb).
3. Spider-Gwen had many little holes (also a too-deep hex-dimple normal map). Make her suit uniform and solid; use a subtle micro-hex.
4. Spider-Man India also had holes. Fix holes across ALL characters; smooth everything.
5. Iron Spider eyes: solid, both eyes symmetrical on the suit.
6. Indian Spider-Man: the weird hand-to-waist attachment must stay removed (hand-waist gap >= +65 mm each side).
7. Everything smoother and sharper across all characters.

## Remaining work
1. Audit and visually review spider-gwen, indian_spiderman, spiderman_2099 (render turnaround + closeups, compare with reference). Fix and iterate until two independent reviewers each score >=9.5/10.
2. Audit all 9 GLBs: watertight, 0 boundary edges, 0 non-manifold edges, ~85k faces, tangents present, feet at y=0, Spot has 2 components, India gap OK. Load-test in three.js.
3. Rebuild `viewer/index.html` from the V2 GLBs (decimate to ~11k tris with a vertex weld first, 768px albedo, 512px normal/ORM, WebP, keep it a single self-contained file, ideally under ~5 MB). Fix the CSS bug where `.tool-btn.is-active` loses its background (use `background-color: var(--primary) !important`). Frame closeups well on the Doc Ock/Goblin faces and Iron Spider eyes.
4. Regenerate showcase renders and a README with images. Enable GitHub Pages for the viewer.

## Hard rules / lessons
- Weld meshes only with `trimesh.Trimesh(vertices=m.vertices.copy(), faces=m.faces.copy(), process=True)`. A bare `merge_vertices()` on a ~1.5M-face mesh used 12 GB RAM and crashed the machine.
- Before decimating, weld UV-seam duplicates (`bmesh.ops.remove_doubles`), or the mesh shatters.
- Bake in Blender 4.0 (no OIDN denoiser; use adaptive sampling and sample clamping). Do not reassign `colorspace_settings` after baking (it blanks images).
- Decimation without weld/hole-fill created boundary/non-manifold edges and micro-shards before. Always re-audit after any decimation.
- Strict-CSP viewer: no fetch, no blob URLs, Tailwind only from gstatic, decode WebP via `createImageBitmap`, meshes via `DecompressionStream`, use `buf.slice` for Uint16Array alignment.
- Quality bar: every character must be approved by two independent review passes at >=9.5/10, judged against the reference image.
- Use parallel subagents where useful (one per character, plus reviewers). Be concise; commit and push regularly.
