#!/usr/bin/env bash
# Check-only: exported hidden must be identical under run and skip at every boundary.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$ROOT/head-equiv-bundle"
OUT=/data/parity4-evidence-20261025/chunk-head-hidden-equivalence
HERE="$ROOT/inputs"
mkdir "$OUT"
export TMPDIR="$ROOT/tmp/head-equiv" CUDA_CACHE_PATH="$ROOT/tmp/head-equiv/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/head-equiv/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 172800 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
(cd "$BUNDLE" && sha256sum --check SHA256SUMS)
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ROOT/inputs/wiki-32k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off
export MESH_SPECIALIZE_CHUNK_HEAD_EQUIVALENCE=on
jq -n '[1,2047,2048,2049,4096,8192,32767]|map({prompt_tokens:.,chunk_rows:2048,capacity:40960,
    output_tokens:16,path:"fresh",depth:4,graph:"off",kv:"bf16",stop_tokens:[],failure:"none"})' > "$OUT/cases.json"
printf 'CHUNK_HEAD_EQUIV_START cases=7\n'
timeout --kill-after=30s 7200 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "@$ROOT/inputs/wiki-32k.txt" \
    --ptx "$BUNDLE/probes.ptx" --device 0 --cases "$OUT/cases.json" --output "$OUT/native" \
    > "$OUT/native.log" 2>&1
jq -e '.all_passed==true and .cases==7' "$OUT/native/summary.json" >/dev/null
for i in 0 1 2 3 4 5 6; do
    case_file="$OUT/native/case-000$i.json"
    jq -e -f "$HERE/chunk-head-equivalence.jq" "$case_file" >/dev/null

    printf 'CHUNK_HEAD_EQUIV_CASE_PASS index=%s\n' "$i"
done
jq -e -s 'map(.chunk_head_equivalence.prompt_tokens)==[1,2047,2048,2049,4096,8192,32767] and
    map(.chunk_head_equivalence.chunk_plan.chunk_count)==[1,1,1,2,2,4,16] and
    (map(.chunk_head_equivalence.run.hidden_sha256)|unique|length)==7' "$OUT"/native/case-*.json >/dev/null
sha256sum "$OUT"/native/case-*.json "$OUT/native/summary.json" > "$OUT/outputs.sha256"
printf 'CHUNK_HEAD_EQUIV_PASS boundaries=7 hidden_exact=true no_tolerance=true no_promotion=true\n'