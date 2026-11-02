#!/usr/bin/env bash
# Parent-owned GPU0 run (helpers must NOT execute). Verify-round reattribution of
# HEAD e7f863fe14 vs NInfer, BF16 and FP8 KV, MTP4, pg19-8k, 256 outputs.
# Capture settings are identical to RT/inputs/ours-nsys-verify.sh (committed
# reattribution f001625a15 inputs), only the bundle differs.
# Usage on Carrack:
#   EVIDENCE_ROOT=/data/parity4-evidence-20261025/reattr-head-e7f863fe14-$(date +%Y%m%d) \
#     bash RT/helper-reattr-run.sh
# Outputs: $EVIDENCE_ROOT/ours/{bf16,fp8}.{nsys-rep,sqlite,json,log},
#          $EVIDENCE_ROOT/ninfer/ only if the old node traces are missing,
#          $EVIDENCE_ROOT/attribution/{attribution.json,attribution.md}.
set -euo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
# Blocking wait for the GPU0 slot (after argument checks).
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock 9
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${HEAD_BUNDLE:-$RT/helper-reattr-gates}
REATTR=${REATTR_PY:-$RT/helper-reattr.py}
PROMPT=$RT/inputs/pg19-8k.txt
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
NINFER_OLD=${NINFER_TRACES:-/data/parity4-evidence-20261025/ninfer-nsys-node-mtp4-8192-20261029}
export PATH="/opt/cuda/bin:$PATH"
mkdir "$OUT" "$OUT/ours"
cd "$RT"
[[ $(cat "$BUNDLE/SOURCE_REVISION") == e7f863fe144c9a8e1fdb0fb124755c45efa0beda ]]
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.txt"
[[ $(docker ps --format '{{.Names}}' | grep -c comfyui-mcp || true) == 0 ]] || {
    echo "comfyui-mcp is running on the GPU host; refusing to profile" >&2; exit 3; }
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$PROMPT" "$REATTR" "$0" > "$OUT/inputs.sha256"

# ---- ours: HEAD defaults (no experimental selectors) --------------------------
(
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
    O=$OUT/ours
    export TMPDIR="$O/tmp" XDG_CACHE_HOME="$O/cache" CUDA_CACHE_PATH="$O/cuda-cache"
    mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
    env | LC_ALL=C sort > "$O/environment.txt"
    for kv in bf16 fp8; do
        export MESH_SPECIALIZE_KV_DTYPE="$kv"
        # node is REQUIRED: graph envelopes cannot attribute kernels.
        nsys profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
            -o "$O/$kv" \
            "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact "$ARTIFACT" --tokens "@$PROMPT" --output-tokens 256 \
            --repetitions 1 --ptx "$BUNDLE/probes.ptx" --device 0 \
            --output "$O/$kv.json" --capacity 40960 > "$O/$kv.log" 2>&1
        nsys export --type sqlite --output "$O/$kv.sqlite" "$O/$kv.nsys-rep" > "$O/$kv-export.log" 2>&1
        nsys stats -r cuda_gpu_kern_sum,nvtx_sum -f csv -o "$O/$kv" "$O/$kv.nsys-rep" > "$O/$kv-stats.log" 2>&1
        echo "REATTR ours $kv captured"
    done
)

# ---- NInfer: reuse the f001625a15 node captures unless missing ----------------
NIN=$NINFER_OLD
for f in bf16.sqlite bf16.json fp8.sqlite fp8.json; do
    [[ -s $NINFER_OLD/$f ]] || NIN=
done
if [[ -z $NIN ]]; then
    echo "REATTR NInfer node traces missing under $NINFER_OLD; recapturing"
    NIN=$OUT/ninfer
    mkdir -p "$NIN"
    (
        export LD_LIBRARY_PATH=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b/build/rtx5090-dev/lib:/opt/cuda/targets/x86_64-linux/lib
        export TMPDIR=$NIN/tmp XDG_CACHE_HOME=$NIN/cache CUDA_VISIBLE_DEVICES=0
        mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
        A=$RT/ninfer-adapter-20261026/ninfer_parity_adapter
        TOK=/data/parity4-evidence-20261025/ninfer-mtp4-8192-frozen-prompt/tokens8192.u32
        sha256sum "$A" "$TOK" > "$NIN/inputs.sha256"
        for kv in bf16 fp8; do
            nsys profile -t cuda,nvtx --cuda-graph-trace=node -o "$NIN/$kv" -f true "$A" \
                --artifact "$ARTIFACT" --tokens "$TOK" --device 0 \
                --max-context 40960 --prefill-chunk 2048 --kv "$kv" --speculation 4 \
                --proposal-head optimized --output-tokens 256 --warmup-output-tokens 6 \
                --temperature 0 --seed 1 --allow-prefix-reuse false --stop none \
                --warmup 1 --repetitions 1 --output "$NIN/$kv.json" > "$NIN/$kv.log" 2>&1
            nsys export --type sqlite --output "$NIN/$kv.sqlite" "$NIN/$kv.nsys-rep" > "$NIN/$kv-export.log" 2>&1
            echo "REATTR ninfer $kv captured"
        done
    )
fi
echo "$NIN" > "$OUT/ninfer-traces.txt"
flock -u 9

# ---- CPU attribution (GPU lock released) --------------------------------------
set +e
python3 "$REATTR" run --ours "$OUT/ours" --ninfer "$NIN" --out "$OUT/attribution" \
    > "$OUT/attribution.log" 2>&1
rc=$?
cat "$OUT/attribution.log"
echo "REATTR_DONE rc=$rc evidence=$OUT"
exit $rc
