#!/usr/bin/env bash
# Parent-only GPU run. The helper never executes this script.
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-mtpdec-gates}
ARTIFACT=${ARTIFACT:-/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer}
TOKENS=${TOKENS:-$RT/inputs/pg19-8k.txt}
mkdir "$OUT"
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$TOKENS" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
# Existing independent logical-byte oracle. Established gate is exact BF16 on
# both dense fixture patterns, two poisoned-output repeats, every output row.
for arm in off on; do
    MESH_SPECIALIZE_MTP_DRAFT_DECODE="$arm" timeout --kill-after=15s 3600 \
        "$BUNDLE/xtask" specialize native-mtp-q8-projection-resident-check \
        --artifact "$ARTIFACT" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --output "$OUT/operator-$arm.json" > "$OUT/operator-$arm.log" 2>&1
    jq -e --arg arm "$arm" '.all_passed == true and .case_count == 16 and
        all(.cases[]; .all_passed == true and
            .result.decode_schedule.selected == $arm and
            .result.result.exact_bf16_mismatches == 0 and
            .result.result.repeat_mismatches == 0)' "$OUT/operator-$arm.json" >/dev/null
done
for pair in 0 1 2 3 4 5 6; do
    order=(off on)
    if (( pair % 2 )); then order=(on off); fi
    for arm in "${order[@]}"; do
        printf 'MTPDEC_PAIR_START pair=%s arm=%s\n' "$pair" "$arm"
        MESH_SPECIALIZE_MTP_DRAFT_DECODE="$arm" timeout --kill-after=15s 1800 \
            "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact "$ARTIFACT" --tokens "@$TOKENS" --output-tokens 256 --repetitions 1 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$pair-$arm.json" \
            --capacity 40960 > "$OUT/$pair-$arm.log" 2>&1
        jq -e --arg arm "$arm" '.completed == true and .configured_capacity == 40960 and
            .execution.stream_forward.mtp_draft_decode.selected == $arm and
            (.repetitions | length) == 1 and
            (.repetitions[0].generated_token_ids | length) == 256 and
            .repetitions[0].prefill_input_tokens == 8192 and
            .repetitions[0].speculation.rounds > 0 and
            .repetitions[0].speculation.mode == "mtp4"' "$OUT/$pair-$arm.json" >/dev/null
        jq --argjson pair "$pair" --arg arm "$arm" '.repetitions[0] as $r |
            $r.speculation as $s | {pair:$pair, arm:$arm, rounds:$s.rounds,
            verify_ms_per_round:($s.phase_seconds.verify * 1000 / $s.rounds),
            draft_ms_per_round:($s.phase_seconds.draft * 1000 / $s.rounds),
            teacher_ms_per_round:($s.phase_seconds.teacher * 1000 / $s.rounds),
            decode_ms_per_round:($r.decode_total_seconds * 1000 / $s.rounds),
            accepted:$s.accepted, drafted:$s.drafted, ids:$r.generated_token_ids}' \
            "$OUT/$pair-$arm.json" > "$OUT/$pair-$arm-summary.json"
        printf 'MTPDEC_PAIR_PASS pair=%s arm=%s\n' "$pair" "$arm"
    done
    jq -e -s '.[0].repetitions[0] as $a | .[1].repetitions[0] as $b |
        $a.generated_token_ids == $b.generated_token_ids and
        $a.speculation.rounds == $b.speculation.rounds and
        $a.speculation.accepted_per_round == $b.speculation.accepted_per_round' \
        "$OUT/$pair-off.json" "$OUT/$pair-on.json" > "$OUT/$pair-identity.json"
done
printf 'MTPDEC_SEVEN_PAIRS_PASS\n'
