#!/usr/bin/env bash
# Parent-only GPU run. The helper does not execute this script.
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
B=${W4ATTN_BUNDLE:-$RT/helper-w4attn/.omo/w4attn-build}
OUT=$(mktemp -d /data/parity4-evidence-20261025/w4attn-request-ab-20261029-XXXXXX)
export CUDA_VISIBLE_DEVICES=0
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
sha256sum "$B/xtask" "$B/probes.ptx" "$0" "$RT/inputs/pg19-8k.txt" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
for kv in bf16 fp8; do
  export MESH_SPECIALIZE_KV_DTYPE=$kv
  for pair in 0 1 2 3 4 5 6; do
    order=(off on)
    if (( pair % 2 )); then order=(on off); fi
    for arm in "${order[@]}"; do
      MESH_SPECIALIZE_FP8_ATTN_W4=$arm timeout --kill-after=30s 1800 "$B/xtask" specialize qwen-model-bench \
        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
        --tokens "@$RT/inputs/pg19-8k.txt" --output-tokens 256 --repetitions 1 \
        --ptx "$B/probes.ptx" --device 0 --capacity 40960 \
        --output "$OUT/$kv-$pair-$arm.json" > "$OUT/$kv-$pair-$arm.log" 2>&1
      jq -e --arg kv "$kv" --arg arm "$arm" --argjson pair "$pair" '
        select(.completed == true) | .repetitions[0] as $r |
        select(($r.generated_token_ids | length) == 256 and $r.speculation.rounds > 0) |
        {kv:$kv, pair:$pair, arm:$arm, generated_token_ids:$r.generated_token_ids,
         rounds:$r.speculation.rounds,
         ms_per_verify_round:(1000 * $r.speculation.phase_seconds.verify / $r.speculation.rounds),
         ms_per_round:(1000 * $r.decode_total_seconds / $r.speculation.rounds),
         request_timing:$r.request_timing,
         selection:[.. | objects | .attention_w4? // empty]} |
        select(.ms_per_verify_round > 0 and (.selection | length) > 0) |
        select(all(.selection[]; .requested == $arm)) |
        select(if $arm == "on" then any(.selection[]; .actual_enqueues > 0) else all(.selection[]; .actual_enqueues == 0) end)
      ' "$OUT/$kv-$pair-$arm.json" > "$OUT/$kv-$pair-$arm.summary.json"
    done
    jq -n --slurpfile off "$OUT/$kv-$pair-off.summary.json" --slurpfile on "$OUT/$kv-$pair-on.summary.json" \
      '{kv:$off[0].kv,pair:$off[0].pair,ids_equal:($off[0].generated_token_ids == $on[0].generated_token_ids),
        off_ms_per_verify_round:$off[0].ms_per_verify_round,on_ms_per_verify_round:$on[0].ms_per_verify_round,
        ratio:($on[0].ms_per_verify_round / $off[0].ms_per_verify_round)}' > "$OUT/$kv-$pair-comparison.json"
    printf 'AB_PAIR_DONE kv=%s pair=%s\n' "$kv" "$pair"
  done
done
jq -s '.' "$OUT"/*-comparison.json > "$OUT/comparisons.json"
printf 'W4ATTN_AB_DONE evidence=%s\n' "$OUT"
