#!/usr/bin/env bash
# Parent-only GPU qualification for MESH_SPECIALIZE_PDL. Helpers must not execute this.
# pdl2: 6aec9da837 + pdl2.patch, default bundle RT/helper-pdl2-gates. The first run's exact-fp8
# failure was the check's legacy BF16-only target seed, not PDL; pdl2 seeds FP8 KV through
# the stream forward and audits the default-on wide draft norms (see diag-splitk-pdl.md).
# Blocking GPU lock (waits for other queued GPU work; never fails fast).
# Order: exact off-vs-draft graph check (BF16, FP8 draft KV), short synccheck and
# racecheck on the same check, then seven alternating off/draft model pairs per KV mode.
set -euo pipefail
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-pdl2-gates}
ARTIFACT=${ARTIFACT:-/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer}
TOKENS=${TOKENS:-$RT/inputs/pg19-8k.txt}
SANITIZER=${SANITIZER:-/opt/cuda/bin/compute-sanitizer}
# Only the audited, launch-attribute-eligible entries; the rest are unchanged code.
AUDITED='regex=^(fp8_embedding_gather|embedding_norm_bf16|native_mtp_concat_rows|native_mtp_q8_sliced_k_fc_c4|native_mtp_q8_projection_(qkv|attention_output|mlp|mlp_down)_c4|native_mtp_gather_columns|attention_qk_prepare_position|attention_kv_append_position|attention_split_decode_bf16_position|attention_split_reduce_bf16|native_mtp_attention_gate|residual_norm_bf16|native_mtp_silu_mul_paired|residual_add_bf16|native_mtp_q4_head_gemv|greedy_bf16_(tiles|finish)|native_mtp_proposal_token|attention_kv_append_fp8_hadamard_position|fp8_kv_grouped_mma_decode_position|mtp_(embedding|residual)_norm_wide)$'
mkdir "$OUT"
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-verify.txt"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$BUNDLE/SOURCE_REVISION" "$TOKENS" "$0" > "$OUT/inputs.sha256"
grep -c 'griddepcontrol.wait;' "$BUNDLE/probes.ptx" > "$OUT/ptx-wait-count.txt"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2 MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_SPECULATION_STOP=none MESH_SPECIALIZE_DECODE_GRAPH=auto
export MESH_SPECIALIZE_VERIFY_GRAPH=auto MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on

set_kv() {
    export MESH_SPECIALIZE_KV_DTYPE=$1
    if [[ $1 == fp8 ]]; then export MESH_SPECIALIZE_MTP_DRAFT_FP8_KV=on
    else export MESH_SPECIALIZE_MTP_DRAFT_FP8_KV=off; fi
}

graph_check() { # kv name [sanitizer args...]
    local kv=$1 name=$2
    shift 2
    set_kv "$kv"
    MESH_SPECIALIZE_PDL=draft timeout --kill-after=30s 7200 "$@" \
        "$BUNDLE/xtask" specialize mtp-draft-graph-check --artifact "$ARTIFACT" \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$name.json" > "$OUT/$name.log" 2>&1
    # Eager-vs-graph (PDL draft), mixed single-launch widths, and the complete
    # off-vs-draft byte comparison of every graph-owned buffer and active cache row.
    jq -e '.all_passed == true and .comparison.all_passed == true and
        .single_launch.all_passed == true and .pdl.all_passed == true and
        .pdl.control == "off" and .pdl.candidate == "draft" and (.pdl.rounds | length) == 16 and
        all(.pdl.rounds[]; .cache_equal == true and all(.buffers[]; .equal == true))' \
        "$OUT/$name.json" > /dev/null
}

for kv in bf16 fp8; do
    printf 'PDL_EXACT_START kv=%s\n' "$kv"
    graph_check "$kv" "exact-$kv"
    printf 'PDL_EXACT_PASS kv=%s\n' "$kv"
done

# Short sanitizer run: the same exact check, restricted to the audited entries.
# racecheck/synccheck see intra-CTA hazards and barrier misuse; inter-grid
# ordering is proven by the byte comparison above, not by these tools.
for tool in synccheck racecheck; do
    for kv in bf16 fp8; do
        printf 'PDL_SANITIZER_START tool=%s kv=%s\n' "$tool" "$kv"
        graph_check "$kv" "$tool-$kv" "$SANITIZER" --tool "$tool" --error-exitcode 3 \
            --kernel-name "$AUDITED"
        if [[ $tool == racecheck ]]; then
            grep -Eq 'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$OUT/$tool-$kv.log"
        else
            grep -q 'ERROR SUMMARY: 0 errors' "$OUT/$tool-$kv.log"
        fi
        if grep -Eq '(ERROR SUMMARY: [1-9]|RACECHECK SUMMARY: [1-9]|[1-9][0-9,]* warnings\))' "$OUT/$tool-$kv.log"; then
            exit 1
        fi
        printf 'PDL_SANITIZER_PASS tool=%s kv=%s\n' "$tool" "$kv"
    done
done

for kv in bf16 fp8; do
    set_kv "$kv"
    for pair in 0 1 2 3 4 5 6; do
        order=(off draft)
        if (( pair % 2 )); then order=(draft off); fi
        for arm in "${order[@]}"; do
            name=$kv-$pair-$arm
            printf 'PDL_PAIR_START %s\n' "$name"
            MESH_SPECIALIZE_PDL=$arm timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
                --artifact "$ARTIFACT" --tokens "@$TOKENS" --output-tokens 256 --repetitions 1 \
                --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$name.json" \
                --capacity 40960 > "$OUT/$name.log" 2>&1
            jq -e --arg arm "$arm" '.completed == true and .configured_capacity == 40960 and
                .execution.stream_forward.pdl.selected == $arm and
                (.repetitions | length) == 1 and
                (.repetitions[0].generated_token_ids | length) == 256 and
                .repetitions[0].prefill_input_tokens == 8192 and
                .repetitions[0].speculation.rounds > 0 and
                .repetitions[0].speculation.mode == "mtp4"' "$OUT/$name.json" > /dev/null
            jq --arg kv "$kv" --arg arm "$arm" --argjson pair "$pair" '.repetitions[0] as $r |
                $r.speculation as $s | {kv:$kv, pair:$pair, arm:$arm, rounds:$s.rounds,
                verify_ms_per_round:($s.phase_seconds.verify * 1000 / $s.rounds),
                draft_ms_per_round:($s.phase_seconds.draft * 1000 / $s.rounds),
                teacher_ms_per_round:($s.phase_seconds.teacher * 1000 / $s.rounds),
                decode_ms_per_round:($r.decode_total_seconds * 1000 / $s.rounds),
                accepted:$s.accepted, drafted:$s.drafted, ids:$r.generated_token_ids}' \
                "$OUT/$name.json" > "$OUT/$name-summary.json"
            printf 'PDL_PAIR_PASS %s\n' "$name"
        done
        # EXACT: IDs, rounds and per-round acceptance must be identical.
        jq -e -s '.[0].repetitions[0] as $a | .[1].repetitions[0] as $b |
            $a.generated_token_ids == $b.generated_token_ids and
            $a.speculation.rounds == $b.speculation.rounds and
            $a.speculation.accepted_per_round == $b.speculation.accepted_per_round' \
            "$OUT/$kv-$pair-off.json" "$OUT/$kv-$pair-draft.json" > "$OUT/$kv-$pair-identity.json"
    done
done
jq -s 'group_by([.kv, .arm]) | map({kv:.[0].kv, arm:.[0].arm,
    deterministic:(map(.ids) | unique | length == 1),
    median_draft_ms_per_round:(map(.draft_ms_per_round) | sort | .[3]),
    median_decode_ms_per_round:(map(.decode_ms_per_round) | sort | .[3]), runs:.})' \
    "$OUT/"*-summary.json > "$OUT/summary.json"
jq -e 'length == 4 and all(.[]; .deterministic and (.runs | length) == 7)' "$OUT/summary.json" > /dev/null
printf 'PDL_ALL_PASS evidence=%s\n' "$OUT"
