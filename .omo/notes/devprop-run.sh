#!/usr/bin/env bash
# shellcheck disable=SC2030,SC2031 # per-case selectors are deliberately subshell-local
# Bundle: RT/helper-devprop-gates = HEAD e8d8d08e57 + devprop.patch (gates: devprop.md).
# Parent-only GPU qualification of MESH_SPECIALIZE_DEVICE_PROPOSAL=on (draft suffix IDs
# copied on device into the verify input; host chain read overlapped with verify).
# Helpers must not execute this script.
# Order: (1) compute-sanitizer memcheck + synccheck, BF16 MTP4 short case, graph auto and
# off, DEVICE_PROPOSAL=on; (2) 7 alternating off/on pairs per KV mode (BF16, FP8), MTP4
# pg19-8k 256 outputs. EXACT: generated IDs, rounds and per-round acceptance must match
# per pair; (3) one non-gating synccheck with MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on, which
# exercises the draft-graph-stream -> legacy -> target-stream event chain.
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking: wait for queued GPU work, never skip
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-devprop-gates}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
TOKENS=$RT/inputs/pg19-8k.txt
SAN=/opt/cuda/bin/compute-sanitizer
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.txt" 2>&1 \
    || { echo "DEVPROP_FAIL bundle checksum"; exit 1; }
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$TOKENS" "$RT/inputs/wiki-32k.txt" "$0" \
    > "$OUT/inputs.sha256"
cp "$BUNDLE/SOURCE_REVISION" "$OUT/"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
nvidia-smi -i 0 > "$OUT/device-before.txt"

# --- 1. Sanitizers: one BF16 MTP4 short case (2049-token prompt, depth 4, 16 outputs) per
# graph mode and tool. DECODE_GRAPH/VERIFY_GRAPH follow the case graph (the harness
# rejects a mismatch). Verdict: rc 0, case passed, ERROR SUMMARY: 0.
sanitize() { # tool graph draft_graph name
    local tool=$1 graph=$2 draft_graph=$3 name=$4 rc=0
    jq -n --arg graph "$graph" '[{prompt_tokens:2049,chunk_rows:2048,capacity:40960,
        output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:"bf16",stop_tokens:[],
        failure:"none"}]' > "$OUT/$name-cases.json"
    (export MESH_SPECIALIZE_DEVICE_PROPOSAL=on MESH_SPECIALIZE_KV_DTYPE=bf16
    export MESH_SPECIALIZE_DECODE_GRAPH=$graph MESH_SPECIALIZE_VERIFY_GRAPH=$graph
    [[ $draft_graph == on ]] && export MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on
    exec timeout --kill-after=30s 7200 "$SAN" --tool "$tool" --error-exitcode 3 \
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
        --tokens "@$RT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --cases "$OUT/$name-cases.json" --output "$OUT/$name" > "$OUT/$name.log" 2>&1) || rc=$?
    local errs pass verdict=PASS
    errs=$(grep -oE "ERROR SUMMARY: [0-9]+" "$OUT/$name.log" | tail -1 || true)
    pass=$(jq -r '.passed // .all_passed // "?"' "$OUT/$name/case-0000.json" 2>/dev/null || echo "?")
    if (( rc != 0 )) || [[ $pass != true || $errs != "ERROR SUMMARY: 0" ]]; then verdict=FAIL; fi
    echo "DEVPROPSAN $verdict tool=$tool graph=$graph draft_graph=$draft_graph rc=$rc case_passed=$pass $errs" \
        | tee -a "$OUT/san-summary.txt"
    [[ $verdict == PASS ]]
}
san_failed=0
for graph in auto off; do for tool in memcheck synccheck; do
    sanitize "$tool" "$graph" off "san-bf16-$graph-$tool" || san_failed=1
done; done
if (( san_failed )); then echo "DEVPROP_SAN_FAIL evidence=$OUT"; exit 1; fi
echo "DEVPROP_SAN_PASS"

# --- 2. Seven alternating off/on pairs per KV mode on the default stack (graphs auto).
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE=$kv
    for pair in 0 1 2 3 4 5 6; do
        order=(off on)
        if (( pair % 2 )); then order=(on off); fi
        for arm in "${order[@]}"; do
            name=$kv-$pair-$arm
            printf 'DEVPROP_PAIR_START %s\n' "$name"
            MESH_SPECIALIZE_DEVICE_PROPOSAL=$arm timeout --kill-after=15s 1800 "$BUNDLE/xtask" \
                specialize qwen-model-bench --artifact "$ART" --tokens "@$TOKENS" \
                --output-tokens 256 --repetitions 1 --ptx "$BUNDLE/probes.ptx" --device 0 \
                --output "$OUT/$name.json" --capacity 40960 > "$OUT/$name.log" 2>&1 \
                || { echo "DEVPROP_FAIL run $name"; exit 1; }
            # `on` must have taken the device path in every round with 2..4 proposals.
            jq -e --arg arm "$arm" '.completed == true and .configured_capacity == 40960 and
                (.repetitions | length) == 1 and
                (.repetitions[0].generated_token_ids | length) == 256 and
                .repetitions[0].prefill_input_tokens == 8192 and
                .repetitions[0].speculation.rounds > 0 and
                .repetitions[0].speculation.mode == "mtp4" and
                ([.. | objects | .device_proposal? | select(type == "object") |
                    select(.selected == $arm and
                        (if $arm == "on" then .rounds > 0 else .rounds == 0 end))]
                    | length) > 0' "$OUT/$name.json" > /dev/null \
                || { echo "DEVPROP_FAIL report $name"; exit 1; }
            jq --arg kv "$kv" --arg arm "$arm" --argjson pair "$pair" '.repetitions[0] as $r |
                $r.speculation as $s | {kv:$kv, pair:$pair, arm:$arm, rounds:$s.rounds,
                accepted_per_round:$s.accepted_per_round,
                wall_ms_per_round:($r.decode_total_seconds * 1000 / $s.rounds),
                decode_tokens_per_second:$r.decode_tokens_per_second,
                draft_plus_verify_ms_per_round:
                    (($s.phase_seconds.draft + $s.phase_seconds.verify) * 1000 / $s.rounds),
                ids:$r.generated_token_ids}' "$OUT/$name.json" > "$OUT/$name-summary.json"
            printf 'DEVPROP_PAIR_PASS %s\n' "$name"
        done
        jq -s '.[0].repetitions[0] as $a | .[1].repetitions[0] as $b |
            {ids_equal:($a.generated_token_ids == $b.generated_token_ids),
             rounds_equal:($a.speculation.rounds == $b.speculation.rounds),
             acceptance_equal:($a.speculation.accepted_per_round == $b.speculation.accepted_per_round)}' \
            "$OUT/$kv-$pair-off.json" "$OUT/$kv-$pair-on.json" > "$OUT/$kv-$pair-identity.json"
        jq -e '.ids_equal and .rounds_equal and .acceptance_equal' "$OUT/$kv-$pair-identity.json" \
            > /dev/null || { echo "DEVPROP_FAIL identity $kv pair $pair"; exit 1; }
    done
done
jq -s 'group_by([.kv, .arm]) | map({kv:.[0].kv, arm:.[0].arm,
    deterministic:(map(.ids) | unique | length == 1),
    wall_ms_per_round:map(.wall_ms_per_round),
    median_wall_ms_per_round:(map(.wall_ms_per_round) | sort | .[3]),
    decode_tokens_per_second:map(.decode_tokens_per_second),
    median_decode_tokens_per_second:(map(.decode_tokens_per_second) | sort | .[3]),
    median_draft_plus_verify_ms_per_round:(map(.draft_plus_verify_ms_per_round) | sort | .[3]),
    runs:map(del(.ids))})' "$OUT/"*-summary.json > "$OUT/summary.json"
jq -e 'length == 4 and all(.[]; .deterministic and (.runs | length) == 7)' "$OUT/summary.json" \
    > /dev/null || { echo "DEVPROP_FAIL summary"; exit 1; }
jq -r '.[] | "DEVPROP_MEDIAN kv=\(.kv) arm=\(.arm) wall_ms_per_round=\(.median_wall_ms_per_round) decode_tok_s=\(.median_decode_tokens_per_second)"' \
    "$OUT/summary.json" | tee "$OUT/medians.txt"
echo "DEVPROP_PAIRS_PASS"

# --- 3. Non-gating: draft graph stream path (MTP_DRAFT_GRAPH=on needs split-decode draft
# attention; a prerequisite refusal is reported, not hidden).
unset MESH_SPECIALIZE_EXECUTION MESH_SPECIALIZE_SPECULATION MESH_SPECIALIZE_STREAM_MAX_ROWS \
    MESH_SPECIALIZE_BENCH_TIMING MESH_SPECIALIZE_CANONICAL_TARGET MESH_SPECIALIZE_SPECULATION_STOP \
    MESH_SPECIALIZE_DECODE_GRAPH MESH_SPECIALIZE_VERIFY_GRAPH MESH_SPECIALIZE_KV_DTYPE
sanitize synccheck auto on san-bf16-auto-synccheck-draftgraph \
    && echo "DEVPROP_DRAFTGRAPH_PASS" || echo "DEVPROP_DRAFTGRAPH_FAIL (non-gating; see log)"
nvidia-smi -i 0 > "$OUT/device-after.txt"
printf 'DEVPROP_ALL_PASS evidence=%s\n' "$OUT"
# Host phase time is not node-level GPU time; no NLL gate (EXACT: identical IDs required).
