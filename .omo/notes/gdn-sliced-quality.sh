#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?workspace root}
OUT=${2:?new evidence directory}
CONTROL="$ROOT/final-bundle-1e9a90fd20"
CANDIDATE="$ROOT/final-bundle-61d5e2a4f1"
COMPARE="$ROOT/gdn-source-61d5e2a4f1/crates/mesh-specialize/validation/scripts/compare_scores.py"
NINFER=/data/parity4-evidence-20261025/pinned-reference-quality/ppl-fp8-c512-s256/report.json
STREAMS=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 86400 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
(cd "$CONTROL"; sha256sum -c SHA256SUMS) > "$OUT/control-checksums.log"
(cd "$CANDIDATE"; sha256sum -c SHA256SUMS) > "$OUT/candidate-checksums.log"
sha256sum "$COMPARE" "$NINFER" "$STREAMS" > "$OUT/quality-inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_KV_DTYPE=fp8
export MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_SCORE_LOGITS_HASH=on
export MESH_SPECIALIZE_FP8_PREFILL_SLICED=on
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for rows in 9 6 8 10; do
    for arm in control candidate repeat; do
        BUNDLE=$CANDIDATE
        [[ $arm != control ]] || BUNDLE=$CONTROL
        printf 'GDN_QUALITY_START rows=%s arm=%s\n' "$rows" "$arm"
        MESH_SPECIALIZE_SCORE_FORWARD_ROWS=$rows timeout --kill-after=15s 7200 \
            "$BUNDLE/xtask" specialize qwen-model-score \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --streams "$STREAMS" --context 512 --stride 256 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/r$rows-$arm" \
            > "$OUT/r$rows-$arm.log" 2>&1
        printf 'GDN_QUALITY_ARM_OK rows=%s arm=%s\n' "$rows" "$arm"
    done
    python3 "$COMPARE" --control "$OUT/r$rows-control" \
        --candidate "$OUT/r$rows-candidate" --repeat "$OUT/r$rows-repeat" \
        --ninfer "$NINFER" --output "$OUT/r$rows-comparison.json" \
        > "$OUT/r$rows-comparison.log" 2>&1
    jq -e '.verdict == "PASS" and .score_record_repeatable == true and
        (.overall.nll_relative_increase | type == "number" and . <= 0.001)' \
        "$OUT/r$rows-comparison.json" > /dev/null
    printf 'GDN_QUALITY_PASS rows=%s\n' "$rows"
done
printf 'GDN_QUALITY_DONE\n'
