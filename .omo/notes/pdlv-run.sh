#!/usr/bin/env bash
# Bundle: RT/helper-pdlv-gates = HEAD e8d8d08e57 + pdl2.patch + pdlv.patch (gates: pdlv.md).
# Parent-only GPU qualification of MESH_SPECIALIZE_PDL=verify (target verify forward, eager
# launches and verify-graph capture). Helpers must not execute this script.
# Order: sanitizer matrix (synccheck + filtered racecheck, graph auto and off, BF16 and FP8
# KV, PDL=verify), then 7 alternating off/verify pairs per KV mode, MTP4 pg19-8k, 256
# outputs. EXACT: generated IDs, rounds and per-round acceptance must match per pair.
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking: wait for any queued GPU work, never skip
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-pdlv-gates}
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
for kv in bf16 fp8; do for graph in auto off; do for tool in synccheck racecheck; do
    name=san-$kv-$graph-$tool
    jq -n --arg graph "$graph" --arg kv "$kv" '[{prompt_tokens:2049,chunk_rows:2048,capacity:40960,
        output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:$kv,stop_tokens:[],failure:"none"}]' \
        > "$OUT/$name-cases.json"
    args=()
    [[ $tool == racecheck ]] && args=("${filt[@]}")
    rc=0
    (export MESH_SPECIALIZE_PDL=verify MESH_SPECIALIZE_KV_DTYPE=$kv
    export MESH_SPECIALIZE_DECODE_GRAPH=$graph MESH_SPECIALIZE_VERIFY_GRAPH=$graph
    exec timeout --kill-after=30s 7200 "$SAN" --tool "$tool" "${args[@]}" --error-exitcode 3 \
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
        --tokens "@$RT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --cases "$OUT/$name-cases.json" --output "$OUT/$name" > "$OUT/$name.log" 2>&1) || rc=$?
    errs=$(grep -oE "ERROR SUMMARY: [0-9]+" "$OUT/$name.log" | tail -1 || true)
    haz=$(grep -oE "RACECHECK SUMMARY: [0-9]+ hazard" "$OUT/$name.log" | tail -1 || true)
    pass=$(jq -r '.passed // .all_passed // "?"' "$OUT/$name/case-0000.json" 2>/dev/null || echo "?")
    verdict=PASS
    if (( rc != 0 )) || [[ $pass != true ]]; then verdict=FAIL; fi
    if [[ $tool == racecheck ]]; then
        [[ $haz == "RACECHECK SUMMARY: 0 hazard" ]] || verdict=FAIL
    else
        [[ $errs == "ERROR SUMMARY: 0" ]] || verdict=FAIL
    fi
    [[ $verdict == PASS ]] || san_failed=1
    echo "PDLVSAN $verdict kv=$kv graph=$graph tool=$tool rc=$rc case_passed=$pass $errs $haz" \
        | tee -a "$OUT/san-summary.txt"
done; done; done
if (( san_failed )); then echo "PDLV_SAN_FAIL evidence=$OUT"; exit 1; fi
echo "PDLV_SAN_PASS"

# --- 2. Seven alternating off/verify pairs per KV mode on the default stack (graphs auto).
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE=$kv
    for pair in 0 1 2 3 4 5 6; do
        order=(off verify)
        if (( pair % 2 )); then order=(verify off); fi
        for arm in "${order[@]}"; do
            name=$kv-$pair-$arm
            printf 'PDLV_PAIR_START %s\n' "$name"
            MESH_SPECIALIZE_PDL=$arm timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize \
                qwen-model-bench --artifact "$ART" --tokens "@$TOKENS" --output-tokens 256 \
                --repetitions 1 --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$name.json" \
                --capacity 40960 > "$OUT/$name.log" 2>&1 || { echo "PDLV_FAIL run $name"; exit 1; }
            jq -e --arg arm "$arm" '.completed == true and .configured_capacity == 40960 and
                ([.. | objects | .pdl? | select(type == "object") | select(.selected == $arm)]
                    | length) > 0 and
                (.repetitions | length) == 1 and
                (.repetitions[0].generated_token_ids | length) == 256 and
                .repetitions[0].prefill_input_tokens == 8192 and
                .repetitions[0].speculation.rounds > 0 and
                .repetitions[0].speculation.mode == "mtp4"' "$OUT/$name.json" > /dev/null \
                || { echo "PDLV_FAIL report $name"; exit 1; }
            jq --arg kv "$kv" --arg arm "$arm" --argjson pair "$pair" '.repetitions[0] as $r |
                $r.speculation as $s | {kv:$kv, pair:$pair, arm:$arm, rounds:$s.rounds,
                verify_ms_per_round:($s.phase_seconds.verify * 1000 / $s.rounds),
                draft_ms_per_round:($s.phase_seconds.draft * 1000 / $s.rounds),
                wall_ms_per_round:($r.decode_total_seconds * 1000 / $s.rounds),
                ids:$r.generated_token_ids}' "$OUT/$name.json" > "$OUT/$name-summary.json"
            printf 'PDLV_PAIR_PASS %s\n' "$name"
        done
        jq -s '.[0].repetitions[0] as $a | .[1].repetitions[0] as $b |
            {ids_equal:($a.generated_token_ids == $b.generated_token_ids),
             rounds_equal:($a.speculation.rounds == $b.speculation.rounds),
             acceptance_equal:($a.speculation.accepted_per_round == $b.speculation.accepted_per_round)}' \
            "$OUT/$kv-$pair-off.json" "$OUT/$kv-$pair-verify.json" > "$OUT/$kv-$pair-identity.json"
        jq -e '.ids_equal and .rounds_equal and .acceptance_equal' "$OUT/$kv-$pair-identity.json" \
            > /dev/null || { echo "PDLV_FAIL identity $kv pair $pair"; exit 1; }
    done
done
jq -s 'group_by([.kv, .arm]) | map({kv:.[0].kv, arm:.[0].arm,
    deterministic:(map(.ids) | unique | length == 1),
    verify_ms_per_round:map(.verify_ms_per_round),
    median_verify_ms_per_round:(map(.verify_ms_per_round) | sort | .[3]),
    wall_ms_per_round:map(.wall_ms_per_round),
    median_wall_ms_per_round:(map(.wall_ms_per_round) | sort | .[3]),
    runs:map(del(.ids))})' "$OUT/"*-summary.json > "$OUT/summary.json"
jq -e 'length == 4 and all(.[]; .deterministic and (.runs | length) == 7)' "$OUT/summary.json" \
    > /dev/null || { echo "PDLV_FAIL summary"; exit 1; }
nvidia-smi -i 0 > "$OUT/device-after.txt"
printf 'PDLV_ALL_PASS evidence=%s\n' "$OUT"
# Host phase time is not node-level GPU time; no NLL gate (EXACT: identical IDs required).
