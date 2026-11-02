#!/usr/bin/env bash
# Parent-only compute-sanitizer gate for the FP8 prompt Q-code shared store (pattn-sts), selector
# UNSET (auto). Helpers must not execute this script. Adapted from RT/inputs/prefill-attn-san-auto.sh.
# Bundle: RT/helper-pattn-sts-gates = 577b99011e + pattn-sts.patch.
#   (1) operator check `prefill-attn-vector-io-check` (byte-exact vio vs v3 work/output/raw; the
#       changed store is in vio's Q staging, v3 is the untouched control) under memcheck,
#       racecheck, synccheck. racecheck is the row that covers the new st.shared.v2.b32;
#   (2) FP8 model case: qwen-prefill-boundary-check, 4097-token prompt (two 2048 chunks + 1-row
#       tail), depth 4, graphs auto. The report must show vector_io_selected=auto,
#       vector_io_applied=true and kernel=..._vio.
# No BF16 rows: the patch only changes the vio entry, which BF16 KV never launches (auto keeps
# attention_prompt_bf16_tiled; that was already sanitized on helper-pattn-auto-gates).
# Every tool is limited with --kernel-name; racecheck also with --launch-count 120.
# Verdict per row: rc 0, case passed, ERROR SUMMARY: 0 / RACECHECK SUMMARY: 0 hazards, and the
# report assertion.
# Run under a memory cap:
#   systemd-run --user --unit=parity-pattn-sts-san --working-directory=$RT -p MemoryMax=48G \
#     -p MemorySwapMax=8G /usr/bin/bash -c "EVIDENCE_ROOT=/data/parity4-evidence-20261025/pattn-sts-san-20261031 \
#       bash $RT/inputs/pattn-sts-san.sh > $RT/tmp/pattn-sts-san.out 2>&1"
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
mem_max=$(cat "$cg/memory.max" 2>/dev/null || echo max)
[[ $mem_max != max ]] || { echo "refusing to run without a cgroup MemoryMax (see header)" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-pattn-sts-gates}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
SAN=/opt/cuda/bin/compute-sanitizer
VIO=attention_prompt_fp8_mma_v3_k_rotated_vio
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
echo "memory.max=$mem_max cgroup=$cg" > "$OUT/memory-limit.txt"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.txt" 2>&1 \
    || { echo "PATTNSTSSAN_FAIL bundle checksum"; exit 1; }
cp "$BUNDLE/SOURCE_REVISION" "$OUT/"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RT/inputs/wiki-32k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done # selector stays UNSET (auto)
export CUDA_VISIBLE_DEVICES=0
env | LC_ALL=C sort | grep -E '^MESH_SPECIALIZE_' > "$OUT/environment.txt" || true
failed=0
limits() { # tool kernel...
    local tool=$1; shift
    local k
    for k in "$@"; do printf '%s\n' --kernel-name "kns=$k"; done
    [[ $tool == racecheck ]] && printf '%s\n' --launch-count 120
    return 0
}
verdict() { # name tool rc passed report_ok
    local name=$1 tool=$2 rc=$3 pass=$4 report_ok=$5 summary v=PASS
    if [[ $tool == racecheck ]]; then
        summary=$(grep -oE "RACECHECK SUMMARY: [0-9]+ hazard" "$OUT/$name.log" | tail -1 || true)
        [[ $summary == "RACECHECK SUMMARY: 0 hazard" ]] || v=FAIL
    else
        summary=$(grep -oE "ERROR SUMMARY: [0-9]+" "$OUT/$name.log" | tail -1 || true)
        [[ $summary == "ERROR SUMMARY: 0" ]] || v=FAIL
    fi
    if (( rc != 0 )) || [[ $pass != true || $report_ok != true ]]; then v=FAIL; fi
    [[ $v == PASS ]] || failed=1
    echo "PATTNSTSSAN $v $name tool=$tool rc=$rc passed=$pass report=$report_ok $summary" \
        | tee -a "$OUT/san-summary.txt"
}

# (1) Operator check: vio launched directly against the v3 control.
for tool in memcheck racecheck synccheck; do
    name=op-$tool rc=0
    mapfile -t args < <(limits "$tool" "$VIO")
    timeout --kill-after=30s 3600 "$SAN" --tool "$tool" "${args[@]}" --error-exitcode 3 \
        "$BUNDLE/xtask" specialize prefill-attn-vector-io-check --ptx "$BUNDLE/probes.ptx" \
        --device 0 --output "$OUT/$name.json" > "$OUT/$name.log" 2>&1 || rc=$?
    pass=$(jq -r '.all_passed' "$OUT/$name.json" 2>/dev/null || echo missing)
    report=$(jq -r --arg k "$VIO" '.candidate == $k and .arithmetic_class == "EXACT vs v3"' \
        "$OUT/$name.json" 2>/dev/null || echo missing)
    verdict "$name" "$tool" "$rc" "$pass" "$report"
done

# (2) FP8 model case with the selector unset.
for tool in memcheck racecheck synccheck; do
    name=model-fp8-$tool rc=0
    jq -n '[{prompt_tokens:4097,chunk_rows:2048,capacity:40960,output_tokens:16,
        path:"fresh",depth:4,graph:"auto",kv:"fp8",stop_tokens:[],failure:"none"}]' \
        > "$OUT/$name-cases.json"
    mapfile -t args < <(limits "$tool" "$VIO" attention_prompt_fp8_mma_v3_merge)
    (export MESH_SPECIALIZE_KV_DTYPE=fp8
    export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
    exec timeout --kill-after=30s 7200 "$SAN" --tool "$tool" "${args[@]}" --error-exitcode 3 \
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
        --tokens "@$RT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --cases "$OUT/$name-cases.json" --output "$OUT/$name" > "$OUT/$name.log" 2>&1) || rc=$?
    case=$OUT/$name/case-0000.json
    pass=$(jq -r '.passed // .all_passed // "?"' "$case" 2>/dev/null || echo '?')
    report=$(jq -r --arg k "$VIO" '.execution.prompt_attention.kv_fp8_prompt_mma as $m |
         $m.vector_io_selected == "auto" and $m.vector_io_applied == true and $m.kernel == $k' \
        "$case" 2>/dev/null || echo missing)
    jq -c '.execution.prompt_attention.kv_fp8_prompt_mma' "$case" > "$OUT/$name-vio-report.json" 2>/dev/null || true
    verdict "$name" "$tool" "$rc" "$pass" "$report"
done
if (( failed )); then echo "PATTNSTSSAN_FAIL evidence=$OUT"; exit 1; fi
echo "PATTNSTSSAN_PASS evidence=$OUT"
