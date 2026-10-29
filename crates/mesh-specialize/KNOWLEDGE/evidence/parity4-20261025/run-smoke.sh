#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-smoke.sh ROOT}" && pwd)
OUT="$ROOT/smoke"
X="$ROOT/bundle/xtask"
P="$ROOT/bundle/probes.ptx"
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export XDG_CACHE_HOME="$ROOT/tmp/cache" CUDA_CACHE_PATH="$ROOT/tmp/cuda"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'SMOKE_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    printf 'SMOKE_BUSY_GPU free_mib=%s\n' "$free"
    exit 2
fi
snapshot() {
    docker ps --format '{{.Names}} {{.Status}}'
    for unit in ninfer-qwen38.service battlecity-comfy.service; do
        printf '%s %s\n' "$unit" "$(systemctl --user is-active "$unit" || true)"
    done
    printf 'comfyui-mcp running=%s\n' "$(docker inspect --format '{{.State.Running}}' comfyui-mcp)"
}
snapshot > "$OUT/state-before.txt"
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
trap 'snapshot > "$OUT/state-after.txt"' EXIT
sha256sum "$X" "$P" "$ROOT/inputs/pg19-8k.txt" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_DECODE_GRAPH=auto
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
printf 'SMOKE_HEAD_START\n'
timeout --kill-after=15s 1800 "$X" specialize qwen-prefill-boundary-check \
    --artifact "$MODEL" --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$P" --device 0 \
    --cases "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-smoke-cases.json" \
    --output "$OUT/head" > "$OUT/head.log" 2>&1
jq -e '.all_passed == true and .cases == 2' "$OUT/head/summary.json" >/dev/null
printf 'SMOKE_HEAD_COMPLETE\n'
for mode in off mtp4; do
    for timing in legacy raw-ids-v2; do
        printf 'SMOKE_TIMING_START mode=%s timing=%s\n' "$mode" "$timing"
        MESH_SPECIALIZE_SPECULATION="$mode" MESH_SPECIALIZE_BENCH_TIMING="$timing" \
            timeout --kill-after=15s 900 "$X" specialize qwen-model-bench \
            --artifact "$MODEL" --tokens "@$ROOT/inputs/pg19-8k.txt" --output-tokens 16 \
            --repetitions 1 --ptx "$P" --device 0 --output "$OUT/$mode-$timing.json" \
            --capacity 40960 > "$OUT/$mode-$timing.log" 2>&1
        jq -e '.completed == true and (.repetitions[0].generated_token_ids | length) == 16' \
            "$OUT/$mode-$timing.json" >/dev/null
    done
    cmp <(jq -c '.repetitions[0] | {generated_token_ids,final_cursor_past}' "$OUT/$mode-legacy.json") \
        <(jq -c '.repetitions[0] | {generated_token_ids,final_cursor_past}' "$OUT/$mode-raw-ids-v2.json")
    jq -e '.warmup.request_timing as $w | .repetitions[0].request_timing as $m |
        $w.contract == "raw-ids-call-return-v2" and $m.contract == $w.contract and
        $w.result_return_ns <= $m.request_enter_ns and
        $m.request_wall_ns == ($m.result_return_ns - $m.request_enter_ns) and
        $m.retained_outputs == 16 and ($m.groups[-1].terminal == true)' \
        "$OUT/$mode-raw-ids-v2.json" >/dev/null
done
printf 'SMOKE_COMPLETE\n'
