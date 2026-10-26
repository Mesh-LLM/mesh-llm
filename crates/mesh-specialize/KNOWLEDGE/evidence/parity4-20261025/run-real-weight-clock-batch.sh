#!/usr/bin/env bash
# One setup and GPU lease for real FC weights and actual speculative lifetime clocks.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$ROOT/real-weight-clock-bundle"
OUT=/data/parity4-evidence-20261025/real-weight-clock-batch
mkdir "$OUT"
export TMPDIR="$ROOT/tmp/real-weight-clock" CUDA_CACHE_PATH="$ROOT/tmp/real-weight-clock/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/real-weight-clock/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 172800 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ROOT/inputs/story-128.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
printf 'REAL_WEIGHT_CLOCK_START scope=real-fc\n'
timeout --kill-after=30s 3600 "$BUNDLE/xtask" specialize native-mtp-q8-fc-pipeline-real-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --ptx "$BUNDLE/probes.ptx" \
    --device 0 --output "$OUT/real-fc.json" > "$OUT/real-fc.log" 2>&1
jq -e '.all_passed==true and (.cases|length)==6 and
    [.cases[].tokens]==[1,5,127,128,129,2048] and
    all(.cases[];.all_passed==true and .runs==16 and .exact_mismatches==0 and
        .guard_mismatches==0 and .input_padding_bytes==0) and
    .physical_parent.expected_sha256==.physical_parent.initial_resident_sha256' "$OUT/real-fc.json" >/dev/null
printf 'REAL_WEIGHT_CLOCK_PASS scope=real-fc\n'
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2 MESH_SPECIALIZE_CANONICAL_TARGET=on
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    for graph in off auto; do
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        for depth in 1 4; do
            export MESH_SPECIALIZE_SPECULATION="mtp$depth"
            for reuse in off on; do
                export MESH_SPECIALIZE_MTP_SESSION_REUSE="$reuse"
                tag="$kv-$graph-$depth-$reuse"
                printf 'REAL_WEIGHT_CLOCK_START scope=request tag=%s\n' "$tag"
                timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
                    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
                    --tokens "@$ROOT/inputs/story-128.txt" --output-tokens 16 --repetitions 2 \
                    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$tag.json" \
                    --capacity 40960 > "$OUT/$tag.log" 2>&1
                jq -e --arg reuse "$reuse" '
                    def clock:
                        .request_enter_ns<=.first_accepted_output_ns and
                        .first_accepted_output_ns<=.last_accepted_output_ns and
                        (.readers_complete_ns|type)=="number" and
                        .last_accepted_output_ns<=.readers_complete_ns and
                        .readers_complete_ns<=.result_return_ns and
                        .request_wall_ns==(.result_return_ns-.request_enter_ns) and
                        (if $reuse=="off" then (.owners_released_ns|type)=="number" and
                            .readers_complete_ns<=.owners_released_ns and
                            .owners_released_ns<=.result_return_ns
                         else .owners_released_ns==null end);
                    .completed==true and .prompt_tokens==106 and (.repetitions|length)==2 and
                    (.warmup.request_timing|clock) and
                    all(.repetitions[];(.generated_token_ids|length)==16 and
                        .final_cursor_past==121 and (.request_timing|clock)) and
                    .repetitions[0].generated_token_ids==.repetitions[1].generated_token_ids and
                    .repetitions[0].speculation.accepted_per_round==.repetitions[1].speculation.accepted_per_round
                    ' "$OUT/$tag.json" >/dev/null
                if [[ $reuse == on ]]; then
                    jq -e -s '.[0].repetitions[0].generated_token_ids==.[1].repetitions[0].generated_token_ids and
                        .[0].repetitions[0].speculation.accepted_per_round==.[1].repetitions[0].speculation.accepted_per_round' \
                        "$OUT/$kv-$graph-$depth-off.json" "$OUT/$tag.json" >/dev/null
                fi
                printf 'REAL_WEIGHT_CLOCK_PASS scope=request tag=%s\n' "$tag"
            done
        done
    done
done
sha256sum "$OUT"/*.json "$OUT"/*.log > "$OUT/outputs.sha256"
printf 'REAL_WEIGHT_CLOCK_COMPLETE eos_draftgraph_tokenmode_matrix_pending=true no_promotion=true\n'
