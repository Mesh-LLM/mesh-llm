#!/usr/bin/env bash
# Parent-only GPU run for MESH_SPECIALIZE_FIVEROW_PROJ. The helper never executes this.
# Operator check, then 7 alternating off/on pairs for BF16 and FP8 KV, MTP4, pg19-8k,
# 256 outputs. EXACT selector: every pair must have identical IDs, rounds and
# per-round acceptance across arms.
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-fiverow-gates}
ARTIFACT=${ARTIFACT:-/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer}
TOKENS=${TOKENS:-$RT/inputs/pg19-8k.txt}
mkdir "$OUT"
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.txt"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$TOKENS" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto

# Operator: bitwise vs fp8_a16_small_t_w16s1 and _pair on every segment, repeats,
# FP64 oracle, RNE, guards; plus synthetic standalone event timing (not model speed).
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize fiverow-projection-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" > "$OUT/operator.log" 2>&1
jq -e '.all_passed == true and .classification == "EXACT" and .case_count == 48 and
    all(.cases[]; .passed == true and all(.segments[];
        .mismatches_vs_w16s1 == 0 and .repeat_mismatches == 0 and
        (.mismatches_vs_w16s1_pair // 0) == 0)) and
    .resources.candidate.local_bytes == 0' "$OUT/operator.json" > /dev/null
jq '{timing: [.timing[] | {channels, current_median_us, candidate_median_us}],
    resources}' "$OUT/operator.json" > "$OUT/operator-summary.json"
printf 'FIVEROW_OPERATOR_PASS\n'

for kv in bf16 fp8; do
    for pair in 0 1 2 3 4 5 6; do
        order=(off on)
        if (( pair % 2 )); then order=(on off); fi
        for arm in "${order[@]}"; do
            name="$kv-$pair-$arm"
            printf 'FIVEROW_PAIR_START kv=%s pair=%s arm=%s\n' "$kv" "$pair" "$arm"
            MESH_SPECIALIZE_KV_DTYPE="$kv" MESH_SPECIALIZE_FIVEROW_PROJ="$arm" \
                timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
                --artifact "$ARTIFACT" --tokens "@$TOKENS" --output-tokens 256 --repetitions 1 \
                --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$name.json" \
                --capacity 40960 > "$OUT/$name.log" 2>&1
            # `on` must actually dispatch both sites; `off` must never dispatch.
            jq -e --arg arm "$arm" --arg kv "$kv" '.execution.stream_forward.verify_schedule.fiverow_projection as $f |
                .completed == true and
                .configured_capacity == 40960 and
                .execution.stream_forward.kv_dtype == $kv and
                $f.requested == $arm and $f.classification == "EXACT" and
                (if $arm == "on" then $f.resolved == true and $f.gdn_enqueues > 0 and
                    $f.attention_enqueues > 0
                 else $f.resolved == false and $f.gdn_enqueues == 0 and
                    $f.attention_enqueues == 0 end) and
                (.repetitions | length) == 1 and
                (.repetitions[0].generated_token_ids | length) == 256 and
                .repetitions[0].prefill_input_tokens == 8192 and
                .repetitions[0].speculation.rounds > 0 and
                .repetitions[0].speculation.mode == "mtp4"' "$OUT/$name.json" > /dev/null
            jq --arg kv "$kv" --argjson pair "$pair" --arg arm "$arm" '.repetitions[0] as $r |
                $r.speculation as $s | {kv:$kv, pair:$pair, arm:$arm, rounds:$s.rounds,
                verify_ms_per_round:($s.phase_seconds.verify * 1000 / $s.rounds),
                draft_ms_per_round:($s.phase_seconds.draft * 1000 / $s.rounds),
                teacher_ms_per_round:($s.phase_seconds.teacher * 1000 / $s.rounds),
                decode_ms_per_round:($r.decode_total_seconds * 1000 / $s.rounds),
                accepted:$s.accepted, drafted:$s.drafted,
                fiverow:.execution.stream_forward.verify_schedule.fiverow_projection,
                ids:$r.generated_token_ids}' "$OUT/$name.json" > "$OUT/$name-summary.json"
            printf 'FIVEROW_PAIR_PASS kv=%s pair=%s arm=%s\n' "$kv" "$pair" "$arm"
        done
        jq -e -s '.[0].repetitions[0] as $a | .[1].repetitions[0] as $b |
            $a.generated_token_ids == $b.generated_token_ids and
            $a.speculation.rounds == $b.speculation.rounds and
            $a.speculation.accepted_per_round == $b.speculation.accepted_per_round' \
            "$OUT/$kv-$pair-off.json" "$OUT/$kv-$pair-on.json" > "$OUT/$kv-$pair-identity.json"
    done
    jq -s 'group_by(.arm) | map({arm: .[0].arm, n: length,
        verify_ms_per_round: (map(.verify_ms_per_round) | sort | .[length / 2 | floor]),
        decode_ms_per_round: (map(.decode_ms_per_round) | sort | .[length / 2 | floor])})' \
        "$OUT"/"$kv"-[0-6]-o*-summary.json > "$OUT/$kv-median-summary.json"
done
printf 'FIVEROW_SEVEN_PAIRS_PASS\n'
