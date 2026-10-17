#!/usr/bin/env bash
set -Eeuo pipefail
R=$(dirname "$(realpath "$0")")
C=/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ
if [[ ${GPU_QA_APPROVED:-} != yes ]]; then
    printf 'NOT RUN: requires parent GPU assignment and separate capacity/service approval.\n' >&2
    exit 2
fi
exec 8>/tmp/mesh-specialize-gpu0.lock
flock -n 8
O=$(mktemp -d "$R/gpu-qa.XXXXXX")
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
for prompt in story-128 pg19-8k tokens-eos-pending tokens-eos-short; do
    stop=none
    if [[ $prompt == tokens-eos-* ]]; then stop=eos; fi
    for graph in on off; do
        for spec in off mtp1 mtp4; do
            for count in 2 3 4 5 6 256; do
                for build in control instrumented; do
                    B="$R/bundle"
                    if [[ $build == control ]]; then B="$C/bundle"; fi
                    name="$build-$prompt-$graph-$spec-$count"
                    env MESH_SPECIALIZE_EXECUTION=stream \
                        MESH_SPECIALIZE_SPECULATION="$spec" \
                        MESH_SPECIALIZE_SPECULATION_STOP="$stop" \
                        MESH_SPECIALIZE_DECODE_GRAPH="$graph" \
                        MESH_SPECIALIZE_VERIFY_GRAPH="$graph" \
                        "$B/xtask" specialize qwen-model-bench \
                        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
                        --tokens "@$R/fixtures/$prompt.txt" \
                        --output-tokens "$count" --repetitions 1 \
                        --ptx "$B/probes.ptx" --device 0 \
                        --output "$O/$name.json" > "$O/$name.log" 2>&1
                done
            done
        done
    done
done
