#!/usr/bin/env bash
# Parent-only compute-sanitizer gate for MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO with the selector
# UNSET (auto). Helpers must not execute this script.
# Bundle: RT/helper-pattn-auto-gates = a774762e87 + prefill-attn-auto.patch.
#   (1) operator check `prefill-attn-vector-io-check` (byte-exact vs v3; launches the vio entry
#       directly, so no selector is involved) under memcheck, racecheck, synccheck;
#   (2) FP8 model case: qwen-prefill-boundary-check, 4097-token prompt (two 2048 chunks + 1-row
#       tail), depth 4, graphs auto. The case report must show vector_io_selected=auto,
#       vector_io_applied=true and kernel=..._vio;
#   (3) BF16 model case, same shape. The report must show vector_io_selected=auto and
#       vector_io_applied=false (vio not launched); the sanitizer targets the BF16 prompt kernel
#       that actually runs.
# Every tool is limited with --kernel-name; racecheck also with --launch-count 120 (an unlimited
# racecheck OOMs a 48G cgroup). Verdict per row: rc 0, case passed, ERROR SUMMARY: 0 /
# RACECHECK SUMMARY: 0 hazards, and the report assertion for model cases.
# Run under a memory cap:
#   systemd-run --user --unit=parity-pattn-san-auto --working-directory=$RT -p MemoryMax=48G \
#     -p MemorySwapMax=8G /usr/bin/bash -c "EVIDENCE_ROOT=/data/parity4-evidence-20261025/prefill-attn-san-auto-20261031 \
#       bash $RT/inputs/prefill-attn-san-auto.sh > $RT/tmp/prefill-attn-san-auto.out 2>&1"
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
mem_max=$(cat "$cg/memory.max" 2>/dev/null || echo max)
[[ $mem_max != max ]] || { echo "refusing to run without a cgroup MemoryMax (see header)" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-pattn-auto-gates}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
SAN=/opt/cuda/bin/compute-sanitizer
VIO=attention_prompt_fp8_mma_v3_k_rotated_vio
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
echo "memory.max=$mem_max cgroup=$cg" > "$OUT/memory-limit.txt"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.txt" 2>&1 \
    || { echo "PATTNSANAUTO_FAIL bundle checksum"; exit 1; }
cp "$BUNDLE/SOURCE_REVISION" "$OUT/"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RT/inputs/wiki-32k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done # selector stays UNSET (auto)
export CUDA_VISIBLE_DEVICES=0
env | LC_ALL=C sort | grep -E '^MESH_SPECIALIZE_' > "$OUT/environment.txt" || true
failed=0
# tool -> filter args; racecheck adds the launch cap.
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
    echo "PATTNSANAUTO $v $name tool=$tool rc=$rc passed=$pass report=$report_ok $summary" \
        | tee -a "$OUT/san-summary.txt"
}

# (1) Operator check: candidate launched directly; report = its own JSON naming the candidate.

# Discriminator: memcheck-only GDN recurrent mismatch. Alternate selector off vs unset (auto).
trial() { # arm idx
    local arm=$1 i=$2 name=disc-$1-$2 rc=0
    jq -n '[{prompt_tokens:4097,chunk_rows:2048,capacity:40960,output_tokens:16,
        path:"fresh",depth:4,graph:"auto",kv:"fp8",stop_tokens:[],failure:"none"}]' > "$OUT/$name-cases.json"
    mapfile -t args < <(limits memcheck "$VIO" attention_prompt_fp8_mma_v3_merge)
    (export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
    [[ $arm == off ]] && export MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO=off
    exec timeout --kill-after=30s 7200 "$SAN" --tool memcheck "${args[@]}" --error-exitcode 3 \
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
        --tokens "@$RT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --cases "$OUT/$name-cases.json" --output "$OUT/$name" > "$OUT/$name.log" 2>&1) || rc=$?
    local c=$OUT/$name/case-0000.json
    echo "DISC $name rc=$rc passed=$(jq -r '.all_passed' $c 2>/dev/null) error=$(jq -r '.error // "none"' $c 2>/dev/null | cut -c1-90) applied=$(jq -r '.execution.prompt_attention.kv_fp8_prompt_mma.vector_io_applied' $c 2>/dev/null) $(grep -o 'ERROR SUMMARY: [0-9]*' $OUT/$name.log | tail -1)" | tee -a "$OUT/disc.txt"
}
for i in 0 1 2; do
  if (( i % 2 )); then trial auto $i; trial off $i; else trial off $i; trial auto $i; fi
done
echo DISC_DONE
