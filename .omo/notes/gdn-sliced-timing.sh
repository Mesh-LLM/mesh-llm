#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?workspace root}
OUT=${2:?new evidence directory}
CONTROL="$ROOT/final-bundle-1e9a90fd20"
CANDIDATE="$ROOT/final-bundle-61d5e2a4f1"
RECEIPT=/data/parity4-evidence-20261025/final-parity-5e82392666/parity-run/receipts/bf16-off-2048/pair0-ours/measured.json
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 86400 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
(cd "$CONTROL"; sha256sum -c SHA256SUMS) > "$OUT/control-checksums.log"
(cd "$CANDIDATE"; sha256sum -c SHA256SUMS) > "$OUT/candidate-checksums.log"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_FP8_PREFILL_SLICED=on
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for rows in 5 6 7 8 9 10 11; do
    jq -r --argjson n "$rows" '.prompt_token_ids[:$n]|map(tostring)|join(",")' "$RECEIPT" > "$OUT/p$rows.txt"
done
sha256sum "$0" "$OUT"/p*.txt > "$OUT/inputs.sha256"
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE=$kv
    for rows in 9 10 6 7 8 5 11; do
        for pair in 0 1 2; do
            order=(control candidate)
            if (( pair % 2 )); then order=(candidate control); fi
            for arm in "${order[@]}"; do
                BUNDLE=$CANDIDATE
                [[ $arm != control ]] || BUNDLE=$CONTROL
                timeout --kill-after=15s 900 "$BUNDLE/xtask" specialize qwen-model-bench \
                    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
                    --tokens "@$OUT/p$rows.txt" --output-tokens 32 --repetitions 3 \
                    --ptx "$BUNDLE/probes.ptx" --device 0 \
                    --output "$OUT/$kv-$rows-$pair-$arm.json" --capacity 40960 \
                    > "$OUT/$kv-$rows-$pair-$arm.log" 2>&1
                printf 'GDN_TIMING_ARM_OK kv=%s rows=%s pair=%s arm=%s\n' "$kv" "$rows" "$pair" "$arm"
            done
            jq -n --slurpfile a "$OUT/$kv-$rows-$pair-control.json" \
                --slurpfile b "$OUT/$kv-$rows-$pair-candidate.json" \
                --arg kv "$kv" --argjson rows "$rows" --argjson pair "$pair" \
                '{kv:$kv,rows:$rows,pair:$pair,
                  prefill_ratio:($b[0].repetitions[-1].prefill_seconds/$a[0].repetitions[-1].prefill_seconds),
                  token_ids_identical:($a[0].repetitions[-1].generated_token_ids==$b[0].repetitions[-1].generated_token_ids)}' \
                > "$OUT/$kv-$rows-$pair-comparison.json"
        done
        printf 'GDN_TIMING_ROWS_DONE kv=%s rows=%s\n' "$kv" "$rows"
    done
done
printf 'GDN_TIMING_DONE\n'
