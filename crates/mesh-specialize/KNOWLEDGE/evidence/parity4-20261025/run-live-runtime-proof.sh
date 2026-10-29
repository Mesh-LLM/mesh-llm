#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-live-runtime-proof.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/context-vmm-bundle"
export TMPDIR="$ROOT/tmp/live-runtime" CUDA_CACHE_PATH="$ROOT/tmp/live-runtime/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/live-runtime/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    for graph in off auto; do
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        jq -n --arg kv "$kv" --arg graph "$graph" '[{prompt_tokens:9,chunk_rows:2048,
            capacity:40960,output_tokens:2,path:"fresh",depth:1,graph:$graph,kv:$kv,
            failure:"none",stop_tokens:[]}]' > "$OUT/$kv-$graph-cases.json"
        printf 'LIVE_SCHEDULER_START kv=%s graph=%s\n' "$kv" "$graph"
        MESH_SPECIALIZE_BOUNDARY_SCHEDULER=on MESH_SPECIALIZE_BOUNDARY_CONTEXT_VMM=on timeout --kill-after=15s 1800 \
            "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
            --cases "$OUT/$kv-$graph-cases.json" --output "$OUT/scheduler-$kv-$graph" > "$OUT/scheduler-$kv-$graph.log" 2>&1
        jq -e '.all_passed==true and .scheduler.all_passed==true and
            .scheduler.actual_forward_calls==20 and .scheduler.independent_requests==2 and
            .scheduler.retired_reservation_units==2 and .context_vmm.all_passed==true and
            .context_vmm.stable_address==true and .context_vmm.middle_unmapped==true' "$OUT/scheduler-$kv-$graph/case-0000.json" >/dev/null
        printf 'LIVE_SCHEDULER_PASS kv=%s graph=%s\n' "$kv" "$graph"
        for arm in off on; do
            printf 'LIVE_PREFIX_START kv=%s graph=%s arm=%s\n' "$kv" "$graph" "$arm"
            cache=off
            [[ $arm == off ]] || cache='{"max_entries":1,"max_bytes":536870912}'
            MESH_SPECIALIZE_PREFIX_CACHE="$cache" MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2 \
                timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
                --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
                --tokens "@$ROOT/inputs/story-128.txt" --output-tokens 32 --repetitions 3 \
                --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/prefix-$kv-$graph-$arm.json" --capacity 40960 \
                > "$OUT/prefix-$kv-$graph-$arm.log" 2>&1
        done
        jq -e -s '.[0] as $cold|.[1] as $cached|
            all(.[];.completed==true and .prompt_tokens==106 and
                all(.repetitions[];(.generated_token_ids|length)==32 and .final_cursor_past==137 and
                    .request_timing.contract=="raw-ids-call-return-v2")) and
            $cold.execution.prefix_cache==null and $cached.execution.prefix_cache.hits==2 and
            $cached.execution.prefix_cache.insertions==1 and
            $cached.execution.prefix_cache.computed_prompt_tokens==106 and
            $cached.execution.prefix_cache.restored_prompt_tokens==212 and
            all(range(0;3);. as $i|$cold.repetitions[$i].generated_token_ids==$cached.repetitions[$i].generated_token_ids)' \
            "$OUT/prefix-$kv-$graph-off.json" "$OUT/prefix-$kv-$graph-on.json" >/dev/null
        printf 'LIVE_PREFIX_REPLAY_PASS kv=%s graph=%s\n' "$kv" "$graph"
    done
done
