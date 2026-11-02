#!/usr/bin/env bash
# Parent-only compute-sanitizer gate for MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO. Helpers must not
# execute this script. Bundle: RT/helper-pattn-gates. Every tool is limited with --kernel-name
# to the candidate producer (and, for the model case, its v3 merge), so racecheck stays small.
#   (1) operator check `prefill-attn-vector-io-check` (16 shapes x 3 split counts, byte-exact vs
#       v3) under memcheck, racecheck, synccheck;
#   (2) model case: qwen-prefill-boundary-check, FP8 KV, 4097-token prompt (two 2048 chunks +
#       1-row tail; chunk 2 has past>0), depth 4, flag on, graphs auto, same three tools.
# Verdict per row: rc 0, check passed, ERROR SUMMARY: 0 / RACECHECK SUMMARY: 0 hazards.
# Run under a memory cap (an unlimited racecheck was OOM-killed at 48G before):
#   systemd-run --user --unit=parity-pattn-san --working-directory=$RT -p MemoryMax=48G \
#     -p MemorySwapMax=8G /usr/bin/bash -c "EVIDENCE_ROOT=/data/parity4-evidence-20261025/prefill-attn-san-20261031 \
#       bash $RT/inputs/prefill-attn-san.sh > $RT/tmp/prefill-attn-san.out 2>&1"
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
mem_max=$(cat "$cg/memory.max" 2>/dev/null || echo max)
[[ $mem_max != max ]] || { echo "refusing to run without a cgroup MemoryMax (see header)" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-pattn-gates}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
SAN=/opt/cuda/bin/compute-sanitizer
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
echo "memory.max=$mem_max cgroup=$cg" > "$OUT/memory-limit.txt"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.txt" 2>&1 \
    || { echo "PATTNSAN_FAIL bundle checksum"; exit 1; }
cp "$BUNDLE/SOURCE_REVISION" "$OUT/"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RT/inputs/wiki-32k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
KNS=(--kernel-name kns=attention_prompt_fp8_mma_v3_k_rotated_vio)
failed=0
verdict() { # name tool rc passed
    local name=$1 tool=$2 rc=$3 pass=$4 summary v=PASS
    if [[ $tool == racecheck ]]; then
        summary=$(grep -oE "RACECHECK SUMMARY: [0-9]+ hazard" "$OUT/$name.log" | tail -1 || true)
        [[ $summary == "RACECHECK SUMMARY: 0 hazard" ]] || v=FAIL
    else
        summary=$(grep -oE "ERROR SUMMARY: [0-9]+" "$OUT/$name.log" | tail -1 || true)
        [[ $summary == "ERROR SUMMARY: 0" ]] || v=FAIL
    fi
    (( rc == 0 )) && [[ $pass == true ]] || v=FAIL
    # A filtered run that never launched the entry is not a pass.
    grep -q "attention_prompt_fp8_mma_v3_k_rotated_vio" "$OUT/$name.log" "$OUT/$name.json" \
        "$OUT/$name"/*.json 2>/dev/null || v=FAIL
    [[ $v == PASS ]] || failed=1
    echo "PATTNSAN $v $name tool=$tool rc=$rc passed=$pass $summary" | tee -a "$OUT/san-summary.txt"
}
for tool in memcheck racecheck synccheck; do
    name=op-$tool rc=0
    timeout --kill-after=30s 3600 "$SAN" --tool "$tool" "${KNS[@]}" --error-exitcode 3 \
        "$BUNDLE/xtask" specialize prefill-attn-vector-io-check --ptx "$BUNDLE/probes.ptx" \
        --device 0 --output "$OUT/$name.json" > "$OUT/$name.log" 2>&1 || rc=$?
    verdict "$name" "$tool" "$rc" "$(jq -r '.all_passed' "$OUT/$name.json" 2>/dev/null || echo missing)"
done
jq -n '[{prompt_tokens:4097,chunk_rows:2048,capacity:40960,output_tokens:16,path:"fresh",
    depth:4,graph:"auto",kv:"fp8",stop_tokens:[],failure:"none"}]' > "$OUT/model-cases.json"
for tool in memcheck racecheck synccheck; do
    name=model-$tool rc=0
    (export MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO=on MESH_SPECIALIZE_KV_DTYPE=fp8
    export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
    exec timeout --kill-after=30s 7200 "$SAN" --tool "$tool" "${KNS[@]}" \
        --kernel-name kns=attention_prompt_fp8_mma_v3_merge --error-exitcode 3 \
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
        --tokens "@$RT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --cases "$OUT/model-cases.json" --output "$OUT/$name" > "$OUT/$name.log" 2>&1) || rc=$?
    verdict "$name" "$tool" "$rc" \
        "$(jq -r '.passed // .all_passed // "?"' "$OUT/$name/case-0000.json" 2>/dev/null || echo '?')"
done
if (( failed )); then echo "PATTNSAN_FAIL evidence=$OUT"; exit 1; fi
echo "PATTNSAN_PASS evidence=$OUT"
