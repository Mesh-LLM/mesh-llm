#!/usr/bin/env bash
# New real chat prompts, same EOS IDs and strict unpublished-suffix gate.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$ROOT/boundary-loader-bundle"
FIXTURES="$ROOT/inputs/short-eos-fixtures"
OUT=/data/parity4-evidence-20261025/canonical-short-eos-discovery
mkdir "$OUT"
jq -e '.tokenizer_sha256=="0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3" and
    .stop_tokens==[248044,248046] and (.prompts|length)==4' "$FIXTURES/manifest.json" >/dev/null
sha256sum "$FIXTURES/manifest.json" "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
export TMPDIR="$ROOT/tmp/short-eos" CUDA_CACHE_PATH="$ROOT/tmp/short-eos/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/short-eos/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 172800 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_CANONICAL_TARGET=on
for name in ok digit planet yes; do
    n=$(jq -r --arg name "$name" '.prompts[]|select(.name==$name)|.prompt_tokens' "$FIXTURES/manifest.json")
    expected=$(jq -r --arg name "$name" '.prompts[]|select(.name==$name)|.file_sha256' "$FIXTURES/manifest.json")
    printf '%s  %s\n' "$expected" "$FIXTURES/$name.txt" | sha256sum --check --status
    matched=true
    for graph in off auto; do
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        jq -n --argjson n "$n" --arg graph "$graph" '[{prompt_tokens:$n,chunk_rows:2048,
            capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:"bf16",
            stop_tokens:[248044,248046],failure:"none"}]' > "$OUT/$name-$graph-cases.json"
        printf 'SHORT_EOS_DISCOVERY_START prompt=%s graph=%s\n' "$name" "$graph"
        timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "@$FIXTURES/$name.txt" \
            --ptx "$BUNDLE/probes.ptx" --device 0 --cases "$OUT/$name-$graph-cases.json" \
            --output "$OUT/$name-$graph" > "$OUT/$name-$graph.log" 2>&1
        if ! jq -e '.all_passed==true and all(.run.continuation,.skip.continuation;
            .ordinary_ids==.speculative_ids and .stopped==true and
            (.speculative_ids|length)>1 and (.speculative_ids|length)<16 and
            .discarded_after_stop>0)' "$OUT/$name-$graph/case-0000.json" >/dev/null; then
            matched=false
        fi
    done
    if [[ $matched == true ]]; then
        jq -n --arg name "$name" --argjson n "$n" '{prompt:$name,prompt_tokens:$n,
            both_bf16_graph_partitions:true,stop_tokens:[248044,248046],gates_relaxed:false}' > "$OUT/matched-fixture.json"
        printf 'SHORT_EOS_DISCOVERY_PASS prompt=%s both_graph_partitions=true\n' "$name"
        exit 0
    fi
done
printf 'SHORT_EOS_DISCOVERY_NO_MATCH\n'
exit 1
