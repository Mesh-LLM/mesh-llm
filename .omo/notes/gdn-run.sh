#!/usr/bin/env bash
# Parent-only GPU0 qualification. The helper must not execute this script.
set -euo pipefail
: "${EVIDENCE_ROOT:?Set EVIDENCE_ROOT to a new absolute evidence directory}"
[[ $EVIDENCE_ROOT == /* ]]
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-gdn-gates}
OUT=$EVIDENCE_ROOT
mkdir "$OUT"
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_GDN_VERIFY_V2=on
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RT/inputs/pg19-8k.txt" "$0" > "$OUT/inputs.sha256"
nvidia-smi -i 0 > "$OUT/device-before.txt"
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize gdn-verify-v2-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" \
    > "$OUT/operator.log" 2>&1
jq -e '.all_passed == true and
    ([.checks[] | select(.case == "record_prepare")] | length) == 5 and
    all(.checks[] | select(.case == "record_prepare");
      .all_passed == true and .bit_mismatch_count == 0 and
      any(.outputs[]; .output == "independent_wide_f64_reference" and .all_passed == true) and
      any(.outputs[]; .output == "state" and .bit_mismatch_count == 0) and
      any(.outputs[]; .output == "pre_state" and .bit_mismatch_count == 0))' \
    "$OUT/operator.json" > /dev/null
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE=$kv
    for pair in 0 1 2 3 4 5 6; do
        order=(off on)
        if (( pair % 2 )); then order=(on off); fi
        for arm in "${order[@]}"; do
            name="$kv-$pair-$arm"
            printf 'GDN_PAIR_START kv=%s pair=%s arm=%s\n' "$kv" "$pair" "$arm"
            MESH_SPECIALIZE_GDN_VERIFY_PREPARE=$arm timeout --kill-after=15s 1800 \
                "$BUNDLE/xtask" specialize qwen-model-bench \
                --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
                --tokens "@$RT/inputs/pg19-8k.txt" --output-tokens 256 --repetitions 1 \
                --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$name.json" \
                --capacity 40960 > "$OUT/$name.log" 2>&1
            jq -e --arg arm "$arm" '.completed == true and
                (.repetitions[0].generated_token_ids | length) == 256 and
                .repetitions[0].speculation.rounds > 0 and
                ([.. | objects | .gdn_verify_prepare? | select(type == "object") |
                    select(.requested == ($arm == "on") and .selected == ($arm == "on"))] | length) > 0' \
                "$OUT/$name.json" > /dev/null
            jq --arg arm "$arm" --arg kv "$kv" --argjson pair "$pair" '.repetitions[0] as $r |
                {pair:$pair, arm:$arm, kv:$kv, rounds:$r.speculation.rounds,
                 verify_ms_per_round:(1000 * $r.speculation.phase_seconds.verify / $r.speculation.rounds),
                 wall_ms_per_round:(1000 * $r.decode_total_seconds / $r.speculation.rounds),
                 generated_token_ids:$r.generated_token_ids, phase_seconds:$r.speculation.phase_seconds}' \
                "$OUT/$name.json" > "$OUT/$name.metrics.json"
            printf 'GDN_PAIR_PASS kv=%s pair=%s arm=%s\n' "$kv" "$pair" "$arm"
        done
        jq -se '.[0].generated_token_ids == .[1].generated_token_ids and .[0].rounds == .[1].rounds' \
            "$OUT/$kv-$pair-off.metrics.json" "$OUT/$kv-$pair-on.metrics.json" > /dev/null
    done
done
jq -s 'group_by(.kv) | map({kv:.[0].kv,
    exact_ids:(map(.generated_token_ids) | unique | length == 1),
    exact_rounds:(map(.rounds) | unique | length == 1),
    arms:(group_by(.arm) | map({arm:.[0].arm,
        verify_ms_per_round:map(.verify_ms_per_round), wall_ms_per_round:map(.wall_ms_per_round)})), runs:.})' \
    "$OUT/"*.metrics.json > "$OUT/summary.json"
jq -e 'all(.[]; .exact_ids and .exact_rounds)' "$OUT/summary.json" > /dev/null
nvidia-smi -i 0 > "$OUT/device-after.txt"
printf 'GDN_PAIRS_PASS evidence=%s\n' "$OUT"
