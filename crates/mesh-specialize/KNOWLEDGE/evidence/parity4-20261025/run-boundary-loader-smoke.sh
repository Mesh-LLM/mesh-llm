#!/usr/bin/env bash
# Two fresh CUDA owners share only the retained verified source descriptor.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$ROOT/boundary-loader-bundle"
OUT=/data/parity4-evidence-20261025/boundary-loader-smoke
PRIOR=/data/parity4-evidence-20261025/combined-shared-boundaries/bf16-off
mkdir "$OUT"
export TMPDIR="$ROOT/tmp/boundary-loader-smoke" CUDA_CACHE_PATH="$ROOT/tmp/boundary-loader-smoke/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/boundary-loader-smoke/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 172800 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ROOT/inputs/wiki-32k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off
export MESH_SPECIALIZE_CANONICAL_TARGET=on MESH_SPECIALIZE_CANONICAL_SHARED_DOWN=on
export MESH_SPECIALIZE_CANONICAL_SHARED_SWIGLU=on
jq -n '[1,2049]|map({prompt_tokens:.,chunk_rows:2048,capacity:40960,output_tokens:16,
    path:"fresh",depth:4,graph:"off",kv:"bf16",stop_tokens:[],failure:"none"})' > "$OUT/cases.json"
printf 'BOUNDARY_LOADER_MODEL_START cases=2\n'
timeout --kill-after=30s 7200 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "@$ROOT/inputs/wiki-32k.txt" \
    --ptx "$BUNDLE/probes.ptx" --device 0 --cases "$OUT/cases.json" --output "$OUT/native" \
    > "$OUT/native.log" 2>&1
jq -e '.all_passed==true and .cases==2' "$OUT/native/summary.json" >/dev/null
jq -e -s 'all(.[];.all_passed==true and .model_source.source_dirty==false and
    .model_source.whole_file_hash_passes==2 and .execution.canonical_target.shared_down_enqueues>0 and
    .execution.canonical_target.shared_swiglu_enqueues>0 and
    all(.run.continuation,.skip.continuation;.ordinary_ids==.speculative_ids and
        (.ordinary_ids|length)==16 and .stopped==false and .discarded_after_stop==0)) and
    .[0].identity==.[1].identity and
    .[0].model_source.startup_verification_seconds==.[1].model_source.startup_verification_seconds' \
    "$OUT/native/case-0000.json" "$OUT/native/case-0001.json" >/dev/null
for report in "$OUT/native"/case-*.json; do
    n=$(jq '.request.tokens|length' "$report")
    reference=''
    for prior in "$PRIOR"/case-*.json; do
        if jq -e --argjson n "$n" '.request.path=="fresh" and .request.depth==4 and
            (.request.tokens|length)==$n' "$prior" >/dev/null; then reference=$prior; break; fi
    done
    [[ -n $reference ]]
    jq -e -s '
        def blob:{bytes,sha256};
        def state:{capacity,past,poisoned,regions:[.regions[]|{range,data:(.data|blob)}]};
        def boundary:{first,index,phase,rows,hidden:(.hidden|blob),target:(.target|state),
            draft:(if .draft==null then null else (.draft|state) end)};
        def result:{request,run:{boundaries:[.run.boundaries[]|boundary],
            continuation:(.run.continuation|{ordinary_ids,speculative_ids,accepted,rounds,stopped,
                discarded_after_stop,target:(.target|state),draft:(.draft|state)})},
            skip:{boundaries:[.skip.boundaries[]|boundary],
            continuation:(.skip.continuation|{ordinary_ids,speculative_ids,accepted,rounds,stopped,
                discarded_after_stop,target:(.target|state),draft:(.draft|state)})}};
        all(.[];.all_passed==true) and (.[0]|result)==(.[1]|result)' "$reference" "$report" >/dev/null
    sha256sum "$reference" "$report" >> "$OUT/prior-binding.sha256"
done
sha256sum "$OUT/native"/case-*.json "$OUT/native/summary.json" > "$OUT/outputs.sha256"
printf 'BOUNDARY_LOADER_MODEL_PASS fresh_contexts=2 retained_verified_source=true no_performance_claim=true\n'
