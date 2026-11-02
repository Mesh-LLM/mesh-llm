#!/usr/bin/env bash
# Parent-only GPU qualification. Never run concurrently with another GPU0 owner.
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-vattn-gates}
OUT=${EVIDENCE_ROOT:-/data/parity4-evidence-20261025/vattn-$(date -u +%Y%m%dT%H%M%SZ)}
[[ $OUT == /* ]]
mkdir "$OUT"
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RT/inputs/pg19-8k.txt" "$0" > "$OUT/inputs.sha256"
nvidia-smi -i 0 > "$OUT/device-before.txt"
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize verify-attention-mma-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" \
    > "$OUT/operator.log" 2>&1
jq -e '.all_passed == true and
    ([.correctness[] | select(.rows == 5 and
      ((.past + .rows) == 512 or (.past + .rows) == 8192 or (.past + .rows) == 32767))] | length) == 3' \
    "$OUT/operator.json" > /dev/null
for pair in 0 1 2 3 4 5 6; do
    order=(off on)
    if (( pair % 2 )); then order=(on off); fi
    for arm in "${order[@]}"; do
        printf 'VATTN_PAIR_START pair=%s arm=%s\n' "$pair" "$arm"
        MESH_SPECIALIZE_VERIFY_ATTENTION_MMA="$arm" timeout --kill-after=15s 1800 \
            "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$RT/inputs/pg19-8k.txt" --output-tokens 256 --repetitions 1 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$pair-$arm.json" \
            --capacity 40960 > "$OUT/$pair-$arm.log" 2>&1
        jq -e --arg arm "$arm" '.completed == true and
            (.repetitions[0].generated_token_ids | length) == 256 and
            .repetitions[0].speculation.rounds > 0 and
            ([.. | objects | .verify_attention_mma? | select(type == "object") |
                select(.selected == ($arm == "on"))] | length) > 0' \
            "$OUT/$pair-$arm.json" > /dev/null
        jq --arg arm "$arm" --argjson pair "$pair" '.repetitions[0] as $r |
            {pair:$pair, arm:$arm, kv:"bf16", rounds:$r.speculation.rounds,
             verify_ms_per_round:(1000 * $r.speculation.phase_seconds.verify / $r.speculation.rounds),
             wall_ms_per_round:(1000 * $r.decode_total_seconds / $r.speculation.rounds),
             generated_token_ids:$r.generated_token_ids,
             phase_seconds:$r.speculation.phase_seconds}' \
            "$OUT/$pair-$arm.json" > "$OUT/$pair-$arm.metrics.json"
        printf 'VATTN_PAIR_PASS pair=%s arm=%s\n' "$pair" "$arm"
    done
done
jq -s 'group_by(.arm) | map({arm:.[0].arm,
    deterministic:(map(.generated_token_ids) | unique | length == 1),
    verify_ms_per_round:map(.verify_ms_per_round),
    wall_ms_per_round:map(.wall_ms_per_round), runs:.})' \
    "$OUT/"*.metrics.json > "$OUT/summary.json"
jq -e 'all(.[]; .deterministic)' "$OUT/summary.json" > /dev/null
nvidia-smi -i 0 > "$OUT/device-after.txt"
printf 'VATTN_PAIRS_PASS evidence=%s\n' "$OUT"
# BF16 only: the selector rejects FP8. This script is not an NLL or sanitizer gate.
# Verify-path NLL <= +0.1% remains mandatory before promotion.
