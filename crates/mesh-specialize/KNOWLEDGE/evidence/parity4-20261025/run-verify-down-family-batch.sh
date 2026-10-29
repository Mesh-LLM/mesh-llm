#!/usr/bin/env bash
# Current SIMT versus sliced-K, not a changed inference policy or NInfer benchmark.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$ROOT/down-family-bundle"
OUT=/data/parity4-evidence-20261025/verify-down-family-comparison
mkdir "$OUT"
export TMPDIR="$ROOT/tmp/down-family" CUDA_CACHE_PATH="$ROOT/tmp/down-family/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/down-family/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 172800 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
printf 'VERIFY_DOWN_FAMILY_START mode=full\n'
timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize verify-fp8-down-family-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/full.json" > "$OUT/full.log" 2>&1
jq -e '.all_passed==true and .defaults_changed==false and (.cases|length)==3 and
    [.cases[].tokens]==[2,3,4] and all(.cases[];.all_passed==true and .n==5120 and .k==17408 and
        (.comparisons|length)==2 and all(.comparisons[];.guards_intact==true and
            .all_outputs_finite_repeatable_rne==true and .worst_error_over_bound<=1) and
        (.timing.pairs|length)==7 and all(.timing.pairs[];.ratio>0))' "$OUT/full.json" >/dev/null
printf 'VERIFY_DOWN_FAMILY_PASS mode=full\n'
sha256sum "$OUT/full.json" "$OUT/full.log" > "$OUT/outputs.sha256"
printf 'VERIFY_DOWN_FAMILY_COMPLETE model_quality_safety_pending=true no_promotion=true\n'
