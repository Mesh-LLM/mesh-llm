#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-operators.sh ROOT}" && pwd)
X=$ROOT/bundle/xtask
P=$ROOT/bundle/probes.ptx
mkdir "$ROOT/operators"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'OPERATORS busy-lock\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    exit 2
fi
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
for op in native-mtp-q8-fc-k64-check prefill-fp8-quantize-check; do
    printf 'OPERATORS start %s\n' "$op"
    CUDA_VISIBLE_DEVICES=0 timeout --kill-after=15s 900 "$X" specialize "$op" \
        --ptx "$P" --device 0 --output "$ROOT/operators/$op.json" \
        > "$ROOT/operators/$op.log" 2>&1
    jq -e '.all_passed == true' "$ROOT/operators/$op.json" >/dev/null
    printf 'OPERATORS done %s\n' "$op"
done
printf 'OPERATORS_COMPLETE\n'
