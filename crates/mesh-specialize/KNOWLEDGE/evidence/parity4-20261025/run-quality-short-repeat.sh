#!/usr/bin/env bash
# Complete only the missing repeat/comparison. Preserve original expensive arms.
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-quality-short-repeat.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
PRIOR=/data/parity4-evidence-20261025/quality-default-fp8-short
X="$ROOT/runtime-score-bundle/xtask"
P="$ROOT/interleaving-bundle/probes.ptx"
HERE="$ROOT/inputs/qualification-next"
COMPARATOR="$ROOT/src/crates/mesh-specialize/validation/scripts/compare_scores.py"
STREAMS=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json
export TMPDIR="$ROOT/tmp/quality-repeat" CUDA_CACHE_PATH="$ROOT/tmp/quality-repeat/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/quality-repeat/cache" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$X" "$P" "$0" "$STREAMS" "$COMPARATOR" \
    "$PRIOR/quality__fp8__512__off/manifest.json" "$PRIOR/quality__fp8__512__on-decode/manifest.json" > "$OUT/inputs.sha256"
for arm in off on-decode; do
    jq -e --arg arm "$arm" --arg kv fp8 --arg mode decode --argjson context 512 \
        --slurpfile control "$HERE/exact-control-env.json" --slurpfile corpus "$HERE/quality-corpus-contract.json" \
        -f "$HERE/score-dispatch.jq" "$PRIOR/quality__fp8__512__$arm/manifest.json" >/dev/null
done
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_SPECULATION=off
export MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_SCORE_LOGITS_HASH=on
printf 'QUALITY_SHORT_REPEAT_START\n'
timeout --kill-after=15s 7200 "$X" specialize qwen-model-score \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --streams "$STREAMS" \
    --context 512 --stride 256 --ptx "$P" --device 0 --output "$OUT/repeat-decode" > "$OUT/repeat.log" 2>&1
jq -e --arg arm repeat-decode --arg kv fp8 --arg mode decode --argjson context 512 \
    --slurpfile control "$HERE/exact-control-env.json" --slurpfile corpus "$HERE/quality-corpus-contract.json" \
    -f "$HERE/score-dispatch.jq" "$OUT/repeat-decode/manifest.json" >/dev/null
python3 "$COMPARATOR" --control "$PRIOR/quality__fp8__512__off" \
    --candidate "$PRIOR/quality__fp8__512__on-decode" --repeat "$OUT/repeat-decode" \
    --ninfer /data/parity4-evidence-20261025/pinned-reference-quality/ppl-fp8-c512-s256/report.json \
    --decode-only --output "$OUT/comparison.json" > "$OUT/compare.log" 2>&1
jq -e '.verdict=="PASS" and (.gates|length)>0 and all(.gates[];.status=="PASS") and
    .score_record_repeatable==true and .overall.nll_relative_increase<=0.001' "$OUT/comparison.json" >/dev/null
sha256sum "$OUT/repeat-decode/manifest.json" "$OUT/comparison.json" > "$OUT/outputs.sha256"
printf 'QUALITY_SHORT_REPEAT_COMPARE_PASS\n'
