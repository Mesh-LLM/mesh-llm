#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-default-proof.sh ROOT}" && pwd)
OUT="$ROOT/default-proof"
BUNDLE="$ROOT/gdn-window-bundle"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'DEFAULT_PROOF_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_DECODE_GRAPH=off
export MESH_SPECIALIZE_VERIFY_GRAPH=off MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" > "$OUT/inputs.sha256"
for mode in unset on off; do
    if [[ "$mode" == unset ]]; then unset MESH_SPECIALIZE_VERIFY_FUSED_GDN;
    else export MESH_SPECIALIZE_VERIFY_FUSED_GDN="$mode"; fi
    rc=0
    timeout --kill-after=15s 900 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
        --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --cases "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-default-proof-cases.json" \
        --output "$OUT/$mode" > "$OUT/$mode.log" 2>&1 || rc=$?
    printf 'DEFAULT_PROOF_CASE mode=%s exit=%s\n' "$mode" "$rc"
    if [[ "$mode" == off ]]; then
        [[ "$rc" == 1 ]]
        jq -e '.all_passed == false and .error == "ordinary/speculative continuation mismatch"' \
            "$OUT/$mode/case-0000.json" >/dev/null
    else
        [[ "$rc" == 0 ]]
        jq -e '.all_passed == true' "$OUT/$mode/case-0000.json" >/dev/null
    fi
done
cmp <(jq -c '.run.continuation | {ordinary_ids,speculative_ids}' "$OUT/unset/case-0000.json") \
    <(jq -c '.run.continuation | {ordinary_ids,speculative_ids}' "$OUT/on/case-0000.json")
printf 'DEFAULT_PROOF_COMPLETE\n'
