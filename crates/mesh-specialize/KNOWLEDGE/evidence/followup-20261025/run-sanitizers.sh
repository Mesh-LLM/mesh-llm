#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-sanitizers.sh ROOT}" && pwd)
mkdir "$ROOT/sanitizers"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'SANITIZER busy-lock\n'; exit 2; }
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
for tool in memcheck synccheck racecheck; do
    for op in native-mtp-q8-fc-k64-check prefill-fp8-quantize-check; do
        printf 'SANITIZER start %s %s\n' "$tool" "$op"
        CUDA_VISIBLE_DEVICES=0 timeout --kill-after=15s 900 \
            /usr/local/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 3 \
            "$ROOT/bundle/xtask" specialize "$op" --ptx "$ROOT/bundle/probes.ptx" \
            --device 0 --output "$ROOT/sanitizers/$tool-$op.json" \
            > "$ROOT/sanitizers/$tool-$op.log" 2>&1
        jq -e '.all_passed == true' "$ROOT/sanitizers/$tool-$op.json" >/dev/null
        printf 'SANITIZER done %s %s\n' "$tool" "$op"
    done
done
printf 'SANITIZERS_COMPLETE\n'
