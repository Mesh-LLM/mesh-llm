#!/usr/bin/env bash
# Require real T16/W4/S1 instrumentation in every tool run; retain full logs.
set -euo pipefail
ROOT=${1:?workspace root}
OUT=${2:?new evidence directory}
BUNDLE="$ROOT/final-bundle-61d5e2a4f1"
RECEIPT=/data/parity4-evidence-20261025/final-parity-5e82392666/parity-run/receipts/bf16-off-2048/pair0-ours/measured.json
KERNEL=fp8_a16_sliced_t16_w4s1
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 86400 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
(cd "$BUNDLE"; sha256sum -c SHA256SUMS) > "$OUT/bundle-checksums.log"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_FP8_PREFILL_SLICED=on MESH_SPECIALIZE_KV_DTYPE=fp8
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for rows in 9 10 6 7 8; do
    jq -r --argjson n "$rows" '.prompt_token_ids[:$n]|map(tostring)|join(",")' "$RECEIPT" > "$OUT/p$rows.txt"
    for check in memcheck synccheck racecheck; do
        printf 'GDN_SAN_START rows=%s tool=%s\n' "$rows" "$check"
        timeout --kill-after=30s 7200 /opt/cuda/bin/compute-sanitizer \
            --tool "$check" --kernel-name "kns=$KERNEL" --error-exitcode 3 \
            --dump-kernel-launches --print-limit 0 --show-backtrace no \
            --log-file "$OUT/$rows-$check.sanitizer.log" \
            "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$OUT/p$rows.txt" --output-tokens 4 --repetitions 1 \
            --ptx "$BUNDLE/probes.ptx" --device 0 \
            --output "$OUT/$rows-$check.json" --capacity 40960 > "$OUT/$rows-$check.log" 2>&1
        count=$(awk -v kernel="$KERNEL" '
            /^========= Launch #/ { instrumented=($0 !~ /filtered/) }
            /^=========   Kernel:/ {
                if (instrumented && $3 == kernel) count++
            }
            END { print count+0; if (count == 0) exit 1 }
        ' "$OUT/$rows-$check.sanitizer.log")
        printf 'GDN_SAN_PASS rows=%s tool=%s instrumented=%s\n' "$rows" "$check" "$count"
    done
done
sha256sum "$0" "$OUT"/p*.txt "$OUT"/*.json "$OUT"/*.log > "$OUT/evidence.sha256"
printf 'GDN_SAN_DONE\n'
