#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-gdn-window-operators.sh ROOT}" && pwd)
OUT="$ROOT/gdn-window-operators"
BUNDLE="$ROOT/gdn-window-bundle"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'GDN_WINDOW_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    printf 'GDN_WINDOW_BUSY_GPU free_mib=%s\n' "$free"
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
docker ps --format '{{.Names}} {{.Status}}' > "$OUT/containers-before.txt"
trap 'docker ps --format "{{.Names}} {{.Status}}" > "$OUT/containers-after.txt"' EXIT
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
CUDA_VISIBLE_DEVICES=0 timeout --kill-after=15s 900 "$BUNDLE/xtask" specialize \
    gdn-verify-fp32-window-check --ptx "$BUNDLE/probes.ptx" --device 0 \
    --output "$OUT/operator.json" > "$OUT/operator.log" 2>&1
jq -e '.all_passed == true and (.cases | length) == 10' "$OUT/operator.json" >/dev/null
printf 'GDN_WINDOW_OPERATORS_COMPLETE\n'
