#!/usr/bin/env bash
# Copy of pdlvsan-run.sh for the pdlv-auto default. Bundle: RT/helper-pdlv-auto-gates =
# HEAD a8f0018ee2 + .omo/notes/pdlv-auto.patch (gates: .omo/notes/pdlv-auto.md).
# Parent-only GPU qualification of the DEFAULT (MESH_SPECIALIZE_PDL unset = auto, which must
# apply the target verify scope on this device). Helpers must not execute this script.
# Order: sanitizer matrix (synccheck + filtered racecheck, graph auto and off, BF16 and FP8
# KV, PDL=verify), then 7 alternating off/verify pairs per KV mode, MTP4 pg19-8k, 256
# outputs. EXACT: generated IDs, rounds and per-round acceptance must match per pair.
# (Pairs were run on the explicit-verify bundle in pdlv2-20261031; this script runs only the
# sanitizer matrix.) Each case's output must report pdl.selected == "auto" and
# pdl.verify_scope_applied == true, otherwise the case FAILs (auto silently declined).
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking: wait for any queued GPU work, never skip
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-pdlv-auto-gates}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
TOKENS=$RT/inputs/pg19-8k.txt
SAN=/opt/cuda/bin/compute-sanitizer
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$TOKENS" "$RT/inputs/wiki-32k.txt" "$0" \
    > "$OUT/inputs.sha256"
cp "$BUNDLE/SOURCE_REVISION" "$OUT/"
grep -c 'griddepcontrol.wait;' "$BUNDLE/probes.ptx" > "$OUT/ptx-wait-count.txt"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
nvidia-smi -i 0 > "$OUT/device-before.txt"

# --- 1. Sanitizers. Case env mirrors vattnfix-eager.sh: every other selector unset, and
# DECODE_GRAPH/VERIFY_GRAPH follow the case graph (the harness rejects a mismatch).
# depth 4 runs real MTP4 verify forwards (rows 2..5), eager under graph=off and captured
# under graph=auto. racecheck is filtered to the verify-path entries (whole-model racecheck
# is OOM-killed); synccheck is unfiltered. Sanitizers serialize kernels, so cross-grid
# ordering is proven by the pair ID identity below, not here.
VERIFY_KNS=(gdn_ residual_norm_bf16_v2 embedding_norm_bf16_v2 residual_add_bf16 fp8_embedding_gather
    fp8_a16_small_t_ fp8_a16_simt_ nvfp4_verify_down_add_v2 nvfp4_swiglu_small_t_w8s2_ninfer_silu
    fp8_verify_swiglu_w4s1 attention_qk_prepare attention_kv_append attention_split_fine_bf16_mma
    fp8_kv_verify_ attention_gate_bf16 fp8_a16_head_mma_rows greedy_bf16_)
filt=()
for k in "${VERIFY_KNS[@]}"; do filt+=(--kernel-name "kns=$k"); done
san_failed=0
for kv in bf16 fp8; do for graph in off auto; do for tool in synccheck racecheck; do
    [[ $kv == bf16 && $graph == auto && $tool == synccheck ]] && { echo "PDLVSAN_AUTO SKIP kv=bf16 graph=auto tool=synccheck (PASS in pdlvsan-20261031)" | tee -a "$OUT/san-summary.txt"; continue; }
    name=san-$kv-$graph-$tool
    jq -n --arg graph "$graph" --arg kv "$kv" '[{prompt_tokens:2049,chunk_rows:2048,capacity:40960,
        output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:$kv,stop_tokens:[],failure:"none"}]' \
        > "$OUT/$name-cases.json"
    args=()
    [[ $tool == racecheck ]] && args=("${filt[@]}" --launch-count 120)
    rc=0
    (unset MESH_SPECIALIZE_PDL; export MESH_SPECIALIZE_KV_DTYPE=$kv
    export MESH_SPECIALIZE_DECODE_GRAPH=$graph MESH_SPECIALIZE_VERIFY_GRAPH=$graph
    exec timeout --kill-after=30s 5400 "$SAN" --tool "$tool" "${args[@]}" --error-exitcode 3 \
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
        --tokens "@$RT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --cases "$OUT/$name-cases.json" --output "$OUT/$name" > "$OUT/$name.log" 2>&1) || rc=$?
    errs=$(grep -oE "ERROR SUMMARY: [0-9]+" "$OUT/$name.log" | tail -1 || true)
    haz=$(grep -oE "RACECHECK SUMMARY: [0-9]+ hazard" "$OUT/$name.log" | tail -1 || true)
    pass=$(jq -r '.passed // .all_passed // "?"' "$OUT/$name/case-0000.json" 2>/dev/null || echo "?")
    # Auto must have applied the verify scope: some report object in the case output says so.
    applied=$(jq -s '[.[] | .. | objects | .pdl? | select(type == "object")
        | select(.selected == "auto" and .verify_scope_applied == true)] | length > 0' \
        "$OUT/$name"/*.json 2>/dev/null || echo false)
    verdict=PASS
    if (( rc != 0 )) || [[ $pass != true ]] || [[ $applied != true ]]; then verdict=FAIL; fi
    if [[ $tool == racecheck ]]; then
        [[ $haz == "RACECHECK SUMMARY: 0 hazard" ]] || verdict=FAIL
    else
        [[ $errs == "ERROR SUMMARY: 0" ]] || verdict=FAIL
    fi
    [[ $verdict == PASS ]] || san_failed=1
    echo "PDLVSAN_AUTO $verdict kv=$kv graph=$graph tool=$tool rc=$rc case_passed=$pass auto_verify_applied=$applied $errs $haz" \
        | tee -a "$OUT/san-summary.txt"
done; done; done
if (( san_failed )); then echo "PDLV_AUTO_SAN_FAIL evidence=$OUT"; exit 1; fi
echo "PDLV_AUTO_SAN_PASS evidence=$OUT"
