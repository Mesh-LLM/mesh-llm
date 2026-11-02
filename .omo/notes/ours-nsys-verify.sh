#!/usr/bin/env bash
# Parent-owned GPU capture. Helpers must NOT execute this script.
set -euo pipefail
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 86400 9

RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$RT/head-bundle-a5e57a21db"
PROMPT="$RT/inputs/pg19-8k.txt"
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
OUT=$(mktemp -d /data/parity4-evidence-20261025/ours-nsys-verify-mtp4-8192-20261029-XXXXXX)
export PATH="/opt/cuda/bin:$PATH"
cd "$RT"

# Prevent experimental selectors inherited from the parent's shell.
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
export MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_DECODE_GRAPH=auto
export MESH_SPECIALIZE_VERIFY_GRAPH=auto
export TMPDIR="$OUT/tmp" XDG_CACHE_HOME="$OUT/cache" CUDA_CACHE_PATH="$OUT/cuda-cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$PROMPT" "$0" > "$OUT/inputs.sha256"
env | LC_ALL=C sort > "$OUT/environment.txt"

for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    # node is REQUIRED. The existing NInfer capture used graph envelopes and
    # therefore cannot identify kernels inside verify/draft CUDA graphs.
    nsys profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
        -o "$OUT/$kv" \
        "$BUNDLE/xtask" specialize qwen-model-bench \
        --artifact "$ARTIFACT" --tokens "@$PROMPT" --output-tokens 256 \
        --repetitions 1 --ptx "$BUNDLE/probes.ptx" --device 0 \
        --output "$OUT/$kv.json" --capacity 40960 > "$OUT/$kv.log" 2>&1
    # qwen-model-bench performs one explicit full-prompt, six-output MTP4 warmup.
    nsys export --type sqlite --output "$OUT/$kv.sqlite" "$OUT/$kv.nsys-rep" \
        > "$OUT/$kv-export.log" 2>&1
    nsys stats -r cuda_gpu_kern_sum,nvtx_sum -f csv -o "$OUT/$kv" \
        "$OUT/$kv.nsys-rep" > "$OUT/$kv-stats.log" 2>&1
done
printf 'OURS_NSYS_VERIFY_EVIDENCE=%s\n' "$OUT"
# CPU analysis, after auditing target+draft prefill boundaries:
# VERIFY_WINDOWS='{"ours-bf16":[START_NS,END_NS],"ours-fp8":[START_NS,END_NS]}' \
# python3 verify-attribution.py ours-bf16="$OUT/bf16.sqlite" ours-fp8="$OUT/fp8.sqlite"
# Obtain the ordered entry-name/grid timeline with:
# python3 verify-attribution.py --timeline ours-bf16="$OUT/bf16.sqlite"
