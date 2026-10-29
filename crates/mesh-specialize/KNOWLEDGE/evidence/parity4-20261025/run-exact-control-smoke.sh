#!/usr/bin/env bash
# Short real-model dispatch proof, not full-corpus quality qualification.
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-exact-control-smoke.sh ROOT}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
X=${OURS_XTASK:-$ROOT/storage-compact-bundle/xtask}
P=${PTX:-$ROOT/storage-compact-bundle/probes.ptx}
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
CONTROL="$here/exact-control-env.json"
STREAMS=${QUALITY_STREAMS:-/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json}
export TMPDIR="$ROOT/tmp/exact-control-smoke" CUDA_CACHE_PATH="$ROOT/tmp/exact-control-smoke/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/exact-control-smoke/cache" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
jq '.corpus_id="exact-control-dispatch-smoke-17" | .streams |= map(.tokens=.tokens[:17])' \
    "$STREAMS" > "$OUT/streams.json"
sha256sum "$X" "$P" "$ARTIFACT" "$CONTROL" "$OUT/streams.json" \
    "$here/score-dispatch.jq" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
for kv in bf16 fp8; do
    selectors=()
    while IFS= read -r pair; do selectors+=("$pair"); done < <(
        jq -r --arg kv "$kv" '.[$kv]|to_entries[]|"\(.key)=\(.value)"' "$CONTROL")
    printf 'EXACT_CONTROL_SMOKE_START kv=%s\n' "$kv"
    env "${selectors[@]}" MESH_SPECIALIZE_KV_DTYPE="$kv" MESH_SPECIALIZE_SCORE_LOGITS_HASH=on \
        timeout --kill-after=15s 1800 "$X" specialize qwen-model-score --artifact "$ARTIFACT" \
        --streams "$OUT/streams.json" --context 512 --stride 256 --ptx "$P" --device 0 \
        --output "$OUT/$kv" > "$OUT/$kv.log" 2>&1
    jq -e --arg arm off --arg kv "$kv" --arg mode decode --argjson context 512 \
        --slurpfile control "$CONTROL" --slurpfile corpus "$here/smoke-corpus-contract.json" \
        -f "$here/score-dispatch.jq" "$OUT/$kv/manifest.json"
    printf 'EXACT_CONTROL_SMOKE_PASS kv=%s\n' "$kv"
done
sha256sum --check "$OUT/inputs.sha256" > "$OUT/input-recheck.txt"
printf 'EXACT_CONTROL_SMOKE_COMPLETE\n'
