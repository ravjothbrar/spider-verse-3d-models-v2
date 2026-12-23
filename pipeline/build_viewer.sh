#!/usr/bin/env bash
# Rebuild viewer/index.html from models/*.glb. Only characters whose GLB or build script changed are redone.
# Needs: blender 4.x, python3 with numpy, scipy, pillow (xatlas is fetched into pipeline/.cache if missing).
# Usage: pipeline/build_viewer.sh [--force] [--check]    env: JOBS=2 (characters processed in parallel)
#   --check exits 1 if viewer/index.html is older than the models, without building.
set -euo pipefail
cd "$(dirname "$0")"
export VIEWER_CACHE="${VIEWER_CACHE:-$PWD/.cache}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$VIEWER_CACHE/py${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$VIEWER_CACHE"

if [ "${1:-}" = --char ]; then          # internal: one character
  id=$2; file=$(python3 -c 'import json,sys; print(next(c["file"] for c in json.load(open("characters.json")) if c["id"]==sys.argv[1]))' "$id")
  head=$(python3 -c 'import json,sys; print(next((c["head"], c["face"]) for c in json.load(open("characters.json")) if c["id"]==sys.argv[1]))' "$id")
  sum=$( { cat "../models/$file" decimate_all.py bake_textures.py glbio.py; echo "$head"; } | sha256sum | cut -d' ' -f1)
  if [ "$(cat "$VIEWER_CACHE/$id.stamp" 2>/dev/null)" = "$sum" ]; then echo "[$id] up to date"; exit 0; fi
  rm -f "$VIEWER_CACHE/$id.stamp"
  log="$VIEWER_CACHE/$id.log"
  if ! { blender -b -t 1 --python-exit-code 1 --python decimate_all.py -- "$id" && python3 bake_textures.py "$id"; } > "$log" 2>&1; then
    echo "[$id] FAILED, see $log"; tail -5 "$log"; exit 1
  fi
  grep -E '^ok' "$log"; echo "$sum" > "$VIEWER_CACHE/$id.stamp"; exit 0
fi

if [ "${1:-}" = --check ]; then exec python3 pack_artifact.py --check; fi
if [ "${1:-}" = --force ]; then rm -f "$VIEWER_CACHE"/*.stamp; fi
python3 -c 'import xatlas' 2>/dev/null || python3 -m pip install -q --target "$VIEWER_CACHE/py" --no-deps xatlas
python3 -c 'import json; [print(c["id"]) for c in json.load(open("characters.json"))]' | xargs -P "${JOBS:-2}" -I{} "$PWD/build_viewer.sh" --char {}
python3 pack_artifact.py
