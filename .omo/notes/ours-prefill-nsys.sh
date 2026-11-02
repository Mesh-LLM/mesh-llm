#!/usr/bin/env bash
# Parent/operator only. Do not run from the CPU-only helper session.
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$RT/head-bundle-a5e57a21db"
OUT=${EVIDENCE_ROOT:?set a new absolute evidence directory}
[[ $OUT == /* ]]
mkdir "$OUT"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export PATH="/opt/cuda/bin:/usr/bin:/bin:$PATH" CUDA_VISIBLE_DEVICES=0
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RT/inputs/pg19-8k.txt" "$0" > "$OUT/inputs.sha256"
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE=$kv
    env | sort > "$OUT/$kv.env"
    nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none \
        --output "$OUT/$kv" \
        "$BUNDLE/xtask" specialize qwen-model-bench \
        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
        --tokens "@$RT/inputs/pg19-8k.txt" --output-tokens 2 --repetitions 1 \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$kv.json" \
        --capacity 40960 > "$OUT/$kv.log" 2>&1
    nsys export --type sqlite --output "$OUT/$kv.sqlite" "$OUT/$kv.nsys-rep"
done
# No STREAM_PROFILE=prefill: its per-launch synchronization distorts host gaps.
# Inspect model-load/warmup separately from the measured request. Include draft
# prompt prefill, but exclude graph preparation and the subsequent decode round.
